"""Does a MorphMimic world model predict what the human/five tracker does in can-pnp?

At every decision of :class:`hskill.s0.official_five_batch.BatchedOfficialFive` the next
``execute_steps`` control steps are predicted twice from the simulated robot state:

- ``chain``: the tracker network and the world model alone. The model's state gives the tracker's next
  proprioception frame (``WorldModel.obs``) and torso orientation; the tracker reads the plan as it does
  in the simulation. Nothing of the simulated future enters.
- ``model``: the world model on the actions the tracker then took in the simulation (its error alone).

Both are stored next to the simulated pelvis and wrist positions. The model's context is the scene's:
the foot friction, no encoder bias, no torso centre-of-mass offset. The load in the hand is not an
input of the model.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from hskill.embodiment import g1_aloha as C

BODIES = ("pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link")


class WorldModelProbe:
    def __init__(self, ctrl, checkpoint: Path, source: Path, foot_friction: float):
        """``checkpoint``: a MorphMimic training checkpoint of the G1; ``source``: the ``src`` of its checkout."""
        sys.path.insert(0, str(Path(source).resolve()))
        from morphmimic.constants import ANCHOR_IDX, JOINT_NAMES, TRACKED_BODY_NAMES
        from morphmimic.model.state import StateNormalizer, StateParts, join_state, split_state
        from morphmimic.model.world_model import WorldModel, WorldModelCfg

        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg, weights = ckpt["cfg"], ckpt["wm"]
        tracker = ctrl.tracker
        if cfg.get("robot", "g1") != "g1" or tuple(JOINT_NAMES) != C.BODY_JOINT_NAMES or tracker.graph is None:
            raise ValueError("Expected a G1 checkpoint, the G1 joint order and the tracker on a GPU")
        if not np.allclose(weights["default_joint_pos"].numpy(), tracker.default_canonical, atol=1e-6):
            raise ValueError("The world model and the tracker measure joints from different default poses")
        self.wm = WorldModel(
            WorldModelCfg(hidden=tuple(cfg["wm_hidden"]), act=cfg["act"], termination=cfg["termination"],
                          layer_norm=cfg["wm_layer_norm"], bf16=cfg["bf16"], frame=cfg["wm_frame"],
                          residual_scale=cfg["residual_scale"], morph_dim=weights["morph"].numel()),
            StateNormalizer(), weights["joint_limits"], weights["default_joint_pos"])
        self.wm.load_state_dict(weights)
        self.wm.to(ctrl.env.device).eval().requires_grad_(False)
        self.ctrl, self.tracker, self.steps = ctrl, tracker, ctrl.fm.execute_steps
        self.parts, self.join, self.split, self.anchor = StateParts, join_state, split_state, ANCHOR_IDX
        names = ctrl.robot.body_names
        self.tracked = [names.index(b) for b in TRACKED_BODY_NAMES]
        self.slots = [TRACKED_BODY_NAMES.index(b) for b in BODIES]
        n = ctrl.env.num_envs
        self.ctx = torch.zeros(n, 33, device=ctrl.env.device)
        self.ctx[:, 0] = foot_friction
        self.bias = torch.zeros(n, 29, device=ctrl.env.device)
        print(f"World model of {Path(checkpoint).name} (iteration {ckpt.get('iteration')}) probes every decision",
              flush=True)

    def state(self):
        """World-model states [N, 240] of the simulated robots (`morphmimic.env.observations.wm_state`)."""
        d, ids = self.ctrl.robot.data, self.tracked
        origin = self.ctrl.env.scene.env_origins[:, None]
        return self.join(self.parts(d.joint_pos[:, self.ctrl.body_ids], d.joint_vel[:, self.ctrl.body_ids],
                                    d.body_link_pos_w[:, ids] - origin, d.body_link_quat_w[:, ids],
                                    d.body_link_lin_vel_w[:, ids], d.body_link_ang_vel_w[:, ids])).float()

    def points(self, states):
        """Positions [..., 3 bodies, 3] of :data:`BODIES` in states [..., 240]."""
        return self.split(states).body_pos[..., self.slots, :]

    def start(self, decisions):
        """Empty records for an episode batch of ``decisions`` plans."""
        n, e = self.ctrl.env.num_envs, self.steps
        nan = lambda *shape: np.full(shape, np.nan, np.float32)  # noqa: E731
        self.out = dict(wm_actual=nan(decisions, n, e + 1, 3, 3), wm_chain=nan(decisions, n, e, 3, 3),
                        wm_model=nan(decisions, n, e, 3, 3), wm_joint_chain=nan(decisions, n),
                        wm_joint_model=nan(decisions, n), wm_joint_moved=nan(decisions, n),
                        wm_action0=nan(decisions, n))
        self.actual = None

    @torch.no_grad()
    def rollout(self):
        """States [N, steps, 240] the tracker network and the world model alone predict for the plan just set
        (call after ``set_plan`` and before the plan's first control step); also keeps the first action."""
        tr, device = self.tracker, self.ctx.device
        state = self.state()
        history = torch.as_tensor(tr.history, device=device)
        fresh = torch.as_tensor(tr.fresh, device=device)
        action = torch.as_tensor(tr.last_action, device=device, dtype=torch.float32)
        chain = []
        for w in range(self.steps):
            frame = self.wm.obs(state, self.bias, action)
            history = torch.cat((history[:, 1:], frame[:, None]), 1)
            if w == 0:  # as the tracker: a restarted world's history is its first frame repeated
                history[fresh] = frame[fresh, None]
            torso = self.split(state).body_quat[:, self.anchor].double()
            action = tr.device_action(tr.device_feeds(history, torso, w)).float()
            if w == 0:
                self.first = action
            state = self.wm.step(state, action, self.ctx)
            chain.append(state)
        return torch.stack(chain, 1)

    @torch.no_grad()
    def wrists(self):
        """World positions [N, steps, 2, 3] the left and right wrist are predicted to reach at the end of each
        control step of the plan just set, under the physics the world model was trained on."""
        return self.points(self.rollout())[:, :, 1:] + self.ctrl.env.scene.env_origins[:, None, None]

    @torch.no_grad()
    def predict(self, decision):
        """Call after ``set_plan`` and before the plan's first control step."""
        self.decision, self.chain = decision, self.rollout()
        self.actual, self.actions = [self.state()], []

    @torch.no_grad()
    def record(self):
        """Call after every control step: stores the plan's predictions once its last step has run."""
        if self.actual is None:
            return
        self.actions.append(torch.as_tensor(self.tracker.last_action, device=self.ctx.device, dtype=torch.float32))
        self.actual.append(self.state())
        if len(self.actions) < self.steps:
            return
        actual, actions = torch.stack(self.actual, 1), torch.stack(self.actions, 1)
        model = self.wm.rollout(actual[:, 0], actions, self.ctx)
        joints = lambda s: self.split(s).joint_pos  # noqa: E731
        rms = lambda a, b: (joints(a) - joints(b)).square().mean(-1).sqrt()  # noqa: E731
        c, last = self.decision, actual[:, -1]
        for key, value in (("wm_actual", self.points(actual)), ("wm_chain", self.points(self.chain)),
                           ("wm_model", self.points(model)), ("wm_joint_chain", rms(self.chain[:, -1], last)),
                           ("wm_joint_model", rms(model[:, -1], last)), ("wm_joint_moved", rms(actual[:, 0], last)),
                           ("wm_action0", (self.first - actions[:, 0]).abs().amax(-1))):
            self.out[key][c] = value.cpu().numpy()
        self.actual = None

    def arrays(self, n):
        """The records of the first ``n`` worlds, for the batch file."""
        return {key: value[:, :n] for key, value in self.out.items()}
