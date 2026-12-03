"""Is the DSRL noise actor's over-command tied to the S0 it was trained with?

Rolls a five-point FlashSAC noise actor (or the FM prior) from recorded phase starts, as in training
(deterministic actor, the training time budget), under one S0-side change the actor never saw:

- ``--can-mass``: the carried load (training: 0.1 kg);
- ``--grip-friction`` / ``--foot-friction``: sliding friction of the finger-can and foot-floor contacts
  (training: 1.0 and 0.6);
- ``--tracker-window``: the frames of the plan the tracker reads (official / spread; other swaps it);
- ``--wrist-offset F L U``: a constant bias (m, pelvis-yaw frame) added to both wrist targets the
  tracker receives. The FM plan (``plan_pos``) is unchanged, so the bias acts between S1 and S0.

``--policy demo`` replaces S1 by the demonstrations' own five-point labels: at every decision the plan is
the recorded motion of the episode's next frames, placed at the robot's pelvis as the FM's prediction is,
with the recorded gripper commands. The recording runs on the clock whatever the robot does, so this is
what S0 makes of the motion S1 was trained to predict. With ``--demo-wrists world`` both wrist targets are
the recording's positions in the world instead (the pelvis and ankles stay placed at the robot's pelvis):
an S1 that also sees where the hand has to be, so the robot's drift over the floor is reached out for.
``--demo-interface motion`` gives the tracker the recording's whole body instead (its joints and torso pose
of the next ten frames, through the export's motion interface, the teacher its five-point interface copies):
the five-point plan is then only recorded. ``--tracker-export`` runs a single-G1 export in place of the release.
``--wrist-feedback G`` (with world wrists) is a diagnostic of whether S0 can be driven onto that motion at
all: at every decision each wrist target is shifted by an offset that grows by G times the wrist's current
distance to the recording (at most 20 cm). ``plans`` stays the recording.

With ``--world-model`` every decision is also predicted by the tracker network and a MorphMimic world
model (``hskill.s0.world_model_probe``; tables: ``experiments/summarize_world_model.py``).

Every control step it stores the measured right wrist, pelvis and can, and every decision the planned
right-wrist path, so the offset between what S1 commands and what S0 does can be read off afterwards
(``experiments/summarize_overcommand.py``). Positions are relative to each world's origin.

    python -m experiments.eval_overcommand --phase PLACE_REACH --output logs/overcommand/PLACE_REACH/base
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for source in ("supermimic-reproduced/src", "hskill/src", "tasks/can_pnp/src"):
    sys.path.insert(0, str(ROOT / source))
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".cache/warp-cu130"))

PHASES = ("APPROACH", "REACH", "CLOSE", "LIFT", "TURN_WALK", "PLACE_REACH", "LOWER", "RELEASE")


def yaw_of(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def set_motor_strength(env, scale, worlds=None):
    """Position gain, damping gain and force limit of the 29 body-joint actuators times ``scale``, in every
    world (or the first ``worlds``): a motor that is weaker or stronger than the one the tracker and the S1
    were trained on. The gripper actuators keep theirs."""
    if scale == 1.0:
        return
    from hskill.embodiment.g1_aloha import BODY_JOINT_NAMES
    from hskill.embodiment.motor_strength import MotorStrength

    motor = MotorStrength(env, BODY_JOINT_NAMES)
    motor.set(torch.arange(worlds or env.num_envs, device=env.device), scale)
    print(f"Motor strength x {scale} on {len(motor.ids)} body actuators (kp {motor.kp.min().item():.0f}.."
          f"{motor.kp.max().item():.0f} -> {scale * motor.kp.min().item():.0f}..{scale * motor.kp.max().item():.0f})",
          flush=True)


def set_contact_friction(env, grip, foot):
    """Sliding friction of the finger-can and the foot-floor contacts, in every world.

    MuJoCo takes the larger friction of two touching geoms (or the one with the higher priority), so the
    values are written to both sides of a contact: the can and the gripper geoms (all 1.0 in the scene),
    and the foot geoms (0.6 with priority over the floor).
    """
    import mujoco

    model = env.sim.mj_model
    names = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
    solid = [bool(model.geom_contype[g] or model.geom_conaffinity[g]) for g in range(model.ngeom)]
    for value, default, keys in ((grip, 1.0, ("aloha2_finger", "gripper_base", "can/can")),
                                 (foot, 0.6, ("ankle_roll_link",))):
        ids = [g for g, name in enumerate(names) if solid[g] and any(k in name for k in keys)]
        was = model.geom_friction[ids, 0]
        if not ids or not np.allclose(was, default):
            raise ValueError(f"Expected sliding friction {default} on the geoms of {keys}, found {np.unique(was)}")
        if value != default:
            model.geom_friction[ids, 0] = value
            env.sim.model.geom_friction[:, ids, 0] = value
            print(f"Sliding friction {default} -> {value} on {len(ids)} geoms of {keys}", flush=True)


class WorldVideo:
    """Third-person MP4 of world 0 with the five-point plan drawn in.

    Coloured lines: the rest of the current plan (pelvis yellow, ankles cyan / pink, wrists blue /
    red). The large red ball is the right-wrist point S1 asks for at this step (plan frame k+1); its
    distance to the hand is the wrist command error, printed in the caption.
    """

    COLORS = ((1., .82, .05, 1.), (.05, .95, .9, 1.), (1., .28, .82, 1.), (.16, .53, 1., 1.), (1., .22, .12, 1.))

    def __init__(self, env, label, size=(960, 640)):
        import mujoco

        self.mujoco, self.env, self.label = mujoco, env, label
        self.model = env.sim.mj_model
        self.data = mujoco.MjData(self.model)
        glob = self.model.vis.global_
        glob.offwidth, glob.offheight = max(glob.offwidth, size[0]), max(glob.offheight, size[1])
        self.size = size
        self.renderer = mujoco.Renderer(self.model, height=size[1], width=size[0])
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 45.0, -35.0, 2.6
        self.pelvis = next(b for b in range(self.model.nbody) if self.model.body(b).name.endswith("pelvis"))
        self.writer = None

    def open(self, path, fps):
        import imageio_ffmpeg

        self.path = path
        self.writer = imageio_ffmpeg.write_frames(str(path), self.size, fps=fps, codec="libx264",
                                                  output_params=["-movflags", "+faststart"])
        self.writer.send(None)

    def _geom(self, scene, kind, size, pos, color):
        if scene.ngeom >= scene.maxgeom:
            return None
        g = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        self.mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float), np.eye(3).flatten(),
                                 np.asarray(color, np.float32))
        return g

    def frame(self, plan, k, caption):
        mj, sim = self.mujoco, self.env.sim
        self.data.qpos[:] = sim.data.qpos[0].cpu().numpy()
        self.data.mocap_pos[:], self.data.mocap_quat[:] = sim.data.mocap_pos[0].cpu().numpy(), sim.data.mocap_quat[0].cpu().numpy()
        self.model.geom_rgba[:] = sim.model.geom_rgba[0].cpu().numpy()
        mj.mj_forward(self.model, self.data)
        self.camera.lookat[:] = self.data.xpos[self.pelvis]
        self.renderer.update_scene(self.data, camera=self.camera)
        scene = self.renderer.scene
        if plan is not None:
            rest = plan[k:]
            for path, color in zip(rest.transpose(1, 0, 2), self.COLORS):
                for a, b in zip(path[:-1], path[1:]):
                    if np.linalg.norm(b - a) > 1e-5 and (g := self._geom(scene, mj.mjtGeom.mjGEOM_CAPSULE, (0, 0, 0), (0, 0, 0), color)):
                        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, .012, np.asarray(a, float), np.asarray(b, float))
            self._geom(scene, mj.mjtGeom.mjGEOM_SPHERE, (.035, 0, 0), plan[min(k + 1, len(plan) - 1), 4], (1., .1, .1, .85))
        image = self.renderer.render()
        from PIL import Image, ImageDraw

        canvas = Image.fromarray(image)
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, self.size[0], 30), fill=(0, 0, 0))
        draw.text((10, 8), f"{self.label}   {caption}", fill=(255, 255, 255))
        self.writer.send(np.ascontiguousarray(np.asarray(canvas)))

    def close(self, outcome):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
            self.path.rename(self.path.with_name(f"{self.path.stem}_{outcome}.mp4"))


class WorldTrace:
    """What ``WorldVideo`` draws, stored instead of drawn: world 0's joint positions, mocap bodies and the plan
    of every frame, with the compiled model beside them (``model.mjb``), for a machine that can render
    (experiments/render_trace.py). Same calls as ``WorldVideo``."""

    def __init__(self, env, label):
        self.env, self.label, self.saved = env, label, False

    def open(self, path, fps):
        import mujoco

        self.path, self.fps, self.rows = path.with_suffix(".npz"), fps, []
        if not self.saved:
            mujoco.mj_saveModel(self.env.sim.mj_model, str(path.parent / "model.mjb"), None)
            self.saved = True

    def frame(self, plan, k, caption):
        sim = self.env.sim
        self.rows.append((sim.data.qpos[0].cpu().numpy().copy(), sim.data.mocap_pos[0].cpu().numpy().copy(),
                          sim.data.mocap_quat[0].cpu().numpy().copy(),
                          np.full((1, 5, 3), np.nan, np.float32) if plan is None else np.asarray(plan, np.float32),
                          k, caption))

    def close(self, outcome):
        if getattr(self, "rows", None):
            length = max(len(r[3]) for r in self.rows)
            plans = np.full((len(self.rows), length, 5, 3), np.nan, np.float32)
            for i, r in enumerate(self.rows):
                plans[i, :len(r[3])] = r[3]
            np.savez_compressed(self.path.with_name(f"{self.path.stem}_{outcome}.npz"),
                                qpos=np.stack([r[0] for r in self.rows]).astype(np.float32),
                                mocap_pos=np.stack([r[1] for r in self.rows]).astype(np.float32),
                                mocap_quat=np.stack([r[2] for r in self.rows]).astype(np.float32),
                                plan=plans, k=np.asarray([r[4] for r in self.rows]),
                                caption=np.asarray([r[5] for r in self.rows]), label=self.label, fps=self.fps,
                                geom_rgba=self.env.sim.model.geom_rgba[0].cpu().numpy())
            self.rows = []


class DemoPlans:
    """Five-point labels and gripper commands of recorded episodes, in the FM's output layout."""

    def __init__(self, root, episodes, horizon, device, body=None):
        """``body``: (MuJoCo model, qpos addresses of the root and the 29 body joints, torso body id, joint
        names) to also load the recorded joints and the torso pose they give (for :meth:`motion_goal`)."""
        import json

        import pandas as pd
        from humanoid_diffusion.keypoints import world_to_keypoints

        self.to_keypoints, self.horizon, self.device, self.data = world_to_keypoints, horizon, device, {}
        self.body = {}
        columns = ["action.left_gripper", "action.right_gripper"]
        if body is not None:
            import mujoco

            model, q_adr, torso, joints = body
            recorded = json.loads((root / "meta/info.json").read_text())["features"]["observation.state"]["names"]
            order = [recorded.index(j) for j in joints]
            data = mujoco.MjData(model)
        for e in sorted(set(episodes)):
            with np.load(root / f"derived/keypoints_v1/episode_{e:06d}.npz") as label:
                pos, quat = label["pos_w"], label["quat_w"]
            frame = pd.read_parquet(root / f"data/chunk-000/episode_{e:06d}.parquet",
                                    columns=columns + (["observation.state"] if body is not None else []))
            width = np.stack([np.stack(frame[c].to_numpy()).reshape(-1) for c in columns], -1)
            self.data[e] = pos, quat, width.astype(np.float32)
            if body is not None:
                q = np.stack(frame["observation.state"].to_numpy())[:, order].astype(np.float64)
                torso_pos, torso_quat = np.empty((len(q), 3)), np.empty((len(q), 4))
                for t in range(len(q)):  # the pelvis is the root body: its recorded pose is the root pose
                    data.qpos[q_adr] = np.concatenate((pos[t, 0], quat[t, 0], q[t]))
                    mujoco.mj_kinematics(model, data)
                    torso_pos[t], torso_quat[t] = data.xpos[torso], data.xquat[torso]
                self.body[e] = tuple(torch.as_tensor(v, device=device) for v in
                                     (q, np.gradient(q, axis=0) * 50.0, torso_pos, torso_quat, pos[:, 0], quat[:, 0]))

    def motion_goal(self, episodes, frames, torso):
        """The tracker's motion goal [N, 670]: the ten recorded frames after ``frames``, for robot torso
        orientations ``torso`` [N, 4]."""
        from hskill.s0.official_five_batch import motion_goal_torch

        parts = [[] for _ in range(6)]
        for e, f in zip(episodes, frames):
            ref = self.body[e]
            idx = torch.clamp(f + 1 + torch.arange(10, device=self.device), max=len(ref[0]) - 1)
            for out, value, window in zip(parts, ref, (idx, idx, idx, idx, idx[0], idx[0])):
                out.append(value[window])
        q, qd, torso_pos, torso_quat, pelvis_pos, pelvis_quat = (torch.stack(p) for p in parts)
        return motion_goal_torch(torso.double(), q, qd, torso_pos, torso_quat, pelvis_pos, pelvis_quat)

    def _stack(self):
        """Every loaded episode in one padded array per quantity (the last frame repeats)."""
        self.index = {e: i for i, e in enumerate(self.data)}
        self.length = np.array([len(v[0]) for v in self.data.values()])
        pad = lambda a: np.concatenate((a, np.repeat(a[-1:], self.length.max() - len(a), 0)))  # noqa: E731
        self.pos, self.quat, self.width = (np.stack([pad(v[i]) for v in self.data.values()]) for i in range(3))

    def prediction(self, episodes, frames):
        """The plans of ``episodes`` from their ``frames`` on (the last frame repeats past the end)."""
        if not hasattr(self, "index"):
            self._stack()
        e = np.array([self.index[x] for x in episodes])
        idx = np.minimum(np.asarray(frames)[:, None] + np.arange(self.horizon), self.length[e, None] - 1)
        pos, quat = self.pos[e[:, None], idx], self.quat[e[:, None], idx]  # [N, H, 5, 3 / 4]
        body = self.to_keypoints(pos, quat, pos[:, :1, 0], quat[:, :1, 0])
        return {"body_action_pred": torch.as_tensor(body, device=self.device),
                "gripper_width_pred": torch.as_tensor(self.width[e[:, None], idx], device=self.device),
                "wrist_pos_w": torch.as_tensor(pos[:, :, 3:5], device=self.device, dtype=torch.float32)}


@torch.inference_mode()
def evaluate(args):
    # The checkpoint catalog stores the frozen inference code beside each release.
    for source in (args.fm.parent / "inference_source", args.tracker_release / "source"):
        sys.path.insert(0, str(source.resolve()))
    from can_pnp.scene.config import CanPnpSceneCfg, HeadCameraCfg, SceneGeometryCfg
    from can_pnp.scene.env_cfg import CanPnpEnvCfgArgs, make_env
    from can_pnp.scene.layout import layout_term
    from can_pnp.starts import GraspStarts, apply_grasp_start
    from can_pnp.task_spec import TaskCfg, TaskTracker
    from hskill.embodiment.g1_aloha import BODY_JOINT_NAMES as C_BODY_JOINT_NAMES
    from hskill.learners.flashsac.network import FlashSACActor
    from hskill.s0.official_five_batch import BatchedOfficialFive
    from humanoid_diffusion.keypoints import KP_BODY_NAMES, keypoints_to_world

    torch.manual_seed(args.seed)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if weights["algorithm"] != "flashsac":
        raise ValueError("Expected a five-point FlashSAC noise actor")
    cfg = weights["config"]
    actor = FlashSACActor(cfg["blocks"], cfg["obs_dim"], cfg["actor_width"], cfg["action_dim"], cfg.get("prior_std"))
    actor.load_state_dict(weights["actor"])
    actor = actor.to("cuda:0").eval()
    trained_window = weights.get("tracker_window", "spread")
    window = {"trained": trained_window, "other": "official" if trained_window == "spread" else "spread"
              }.get(args.tracker_window, args.tracker_window)

    # The training time budget: 1.5 x the demonstration's time from the start to RELEASE, plus 4 s.
    starts = GraspStarts(phase=PHASES, measured_gripper=weights["measured_gripper"])
    phase_ids, frames = starts.phase_ids.tolist(), starts.frame.tolist()
    release = {ep: f for ep, f, ph in zip(starts.episode_ids, frames, phase_ids) if PHASES[ph] == "RELEASE"}
    from can_pnp.starts import VAL_EPISODES

    member = {"all": lambda e: True, "val": lambda e: e in VAL_EPISODES, "train": lambda e: e not in VAL_EPISODES}
    candidates = np.array([i for i, ph in enumerate(phase_ids)
                           if PHASES[ph] == args.phase and member[args.episode_set](starts.episode_ids[i])])
    rows = np.sort(np.random.default_rng(args.seed).choice(candidates, min(args.episodes, len(candidates)),
                                                         replace=False))
    budget_s = np.array([min(1.5 * max(release[starts.episode_ids[i]] - frames[i], 0) / 50.0 + 4.0, args.seconds)
                         for i in rows])

    geo = SceneGeometryCfg(can_mass=args.can_mass)
    env = make_env(CanPnpEnvCfgArgs(num_envs=args.batch, randomize=False, seed=args.seed,
                                    enable_time_out=False, nan_termination=True,
                                    scene=CanPnpSceneCfg(geometry=geo, camera=HeadCameraCfg(width=320, height=240))),
                   device="cuda:0")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        # As in training: silence the linesearch print baked into the kernels (dynamics unchanged).
        from mujoco_warp._src.types import OverflowType

        env.sim.wp_model.opt.warn_overflow = int(env.sim.wp_model.opt.warn_overflow) & ~int(OverflowType.LS_ITERATIONS)
        set_contact_friction(env, args.grip_friction, args.foot_friction)
        # --twin: worlds [half:] shadow worlds [:half] under the nominal physics (see the twin block below).
        half = args.batch // 2 if args.twin else args.batch
        if args.twin and (args.batch % 2 or args.policy == "demo" or weights.get("feedback_segments")):
            raise ValueError("--twin needs an even --batch, an FM-planned policy and no execution feedback")
        set_motor_strength(env, args.motor_strength, half)
        env.sim.create_graph()
        if args.record_torque:
            from hskill.embodiment.g1_aloha import BODY_JOINT_NAMES as torque_names

            where = {name: int(act.global_ctrl_ids[i]) for act in env.scene["robot"].actuators
                     for i, name in enumerate(act.target_names)}
            torque_ids = torch.tensor([where[name] for name in torque_names], device=env.device)
            torque_limit = env.sim.get_default_field("actuator_forcerange")[torque_ids, 1].abs().expand(args.batch, -1).clone()
            torque_limit[:half] *= args.motor_strength
        # The noise actor's own setting unless --carry-lead is given.
        carry_lead = weights.get("carry_lead", 0.0) if args.carry_lead is None else args.carry_lead
        continue_frames = weights.get("continue_frames", 0) if args.continue_frames is None else args.continue_frames
        ctrl = BatchedOfficialFive(env, args.fm, args.tracker_release, fm_batch=min(args.fm_batch, args.batch),
                                   tracker_weights=args.tracker_weights, tracker_export=args.tracker_export,
                                   gripper_hysteresis=weights["gripper_hysteresis"], tracker_window=window,
                                   carry_lead=carry_lead, lead_limit=args.lead_limit,
                                   continue_frames=continue_frames, continue_strength=args.continue_strength)
        fm = ctrl.fm.eval()
        latent_frames = 1 if weights["noise_repeat"] else fm.horizon
        assert cfg["action_dim"] == latent_frames * fm.action_dim
        scale = weights["noise_scale"]
        robot = ctrl.robot.data
        wrist = ctrl.robot.body_names.index(KP_BODY_NAMES[4])
        can = env.scene["can"].data
        fingers = [env.scene[f"finger_{side}_can_contacts"] for side in ("l", "r")]
        origin = env.scene.env_origins
        ids = torch.arange(args.batch, device=env.device)
        task_cfg = TaskCfg(upright_release=weights["upright_release"], throw_speed=weights["throw_speed"])

        bias = torch.tensor(args.wrist_offset, device=env.device, dtype=torch.float32)
        if bias.abs().sum() > 0:
            planned = ctrl.tracker_targets

            def biased():
                """The plan with both wrist targets shifted by the bias in the pelvis-yaw frame."""
                pos = planned().clone()
                yaw = yaw_of(robot.body_link_quat_w[:, ctrl.pelvis])
                c, s = torch.cos(yaw), torch.sin(yaw)
                shift = torch.stack((c * bias[0] - s * bias[1], s * bias[0] + c * bias[1],
                                     bias[2].expand_as(c)), -1)
                pos[:, :, 3:5] += shift[:, None, None].to(pos.dtype)
                return pos

            ctrl.tracker_targets = biased

        def contact():
            return torch.stack([f.data.found.flatten(1).gt(0).any(1) for f in fingers]).all(0)

        steps_e = fm.execute_steps
        if args.wrist_feedback:
            if args.policy != "demo" or args.demo_wrists != "world" or bias.abs().sum() > 0:
                raise ValueError("--wrist-feedback needs --policy demo --demo-wrists world and no --wrist-offset")
            intended = ctrl.tracker_targets

            def corrected():
                pos = intended().clone()
                pos[:, :, 3:5] += feedback[:, None].to(pos.dtype)
                return pos

            ctrl.tracker_targets = corrected
        demo = None
        if args.policy == "demo":
            body = None
            if args.demo_interface == "motion":
                model, idx = env.sim.mj_model, ctrl.robot.indexing
                q_adr = torch.cat([idx.free_joint_q_adr, idx.joint_q_adr[ctrl.body_ids]]).cpu().numpy()
                torso = next(b for b in range(model.nbody) if model.body(b).name.endswith("torso_link"))
                body = model, q_adr, torso, C_BODY_JOINT_NAMES
            demo = DemoPlans(args.demo_root, [starts.episode_ids[i] for i in rows], fm.horizon, env.device, body)
            if body is not None:
                clock = {}
                ctrl.tracker.enable_motion()
                ctrl.tracker.motion = lambda torso: demo.motion_goal(clock["episodes"], clock["frames"], torso)
        execution = None
        if args.policy == "actor" and weights.get("feedback_segments"):
            # The actor also reads what its last plans asked of the body and what happened (as in training).
            from hskill.s0.execution_feedback import ExecutionFeedback

            execution = ExecutionFeedback(args.batch, weights["feedback_segments"], env.device)
            fb_points = [ctrl.robot.body_names.index(name) for name in KP_BODY_NAMES[1:5]]
            fb_pelvis = ctrl.robot.body_names.index(KP_BODY_NAMES[0])
            reach = min(steps_e, fm.horizon - 1)
        probe = None
        if args.world_model:
            from hskill.s0.world_model_probe import WorldModelProbe

            probe = WorldModelProbe(ctrl, args.world_model, args.world_model_source, args.foot_friction)
        video = WorldVideo(env, args.video_label or args.checkpoint.stem) if args.video else None
        if args.video_trace:
            video, args.video = WorldTrace(env, args.video_label or args.checkpoint.stem), args.video_trace
        if args.twin:
            import mujoco

            mj = env.sim.mj_model
            free = [int(mj.jnt_qposadr[j]) for j in range(mj.njnt) if mj.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
            free_cols = torch.tensor([a + d for a in free for d in range(3)], device=env.device)
            shift = (env.scene.env_origins[half:] - env.scene.env_origins[:half]).repeat(1, len(free))

            def mirror():
                """The twins take the sources' simulation state, tracker memory and gripper latch."""
                data, tr = env.sim.data, ctrl.tracker
                q = data.qpos[:half].clone()
                q[:, free_cols] += shift.to(q.dtype)
                data.qpos[half:] = q
                data.qvel[half:] = data.qvel[:half].clone()
                data.qacc_warmstart[half:] = data.qacc_warmstart[:half].clone()
                env.sim.forward()
                tr.history[half:], tr.fresh[half:], tr.last_action[half:] = tr.history[:half], tr.fresh[:half], tr.last_action[:half]
                ctrl.grip_closed[half:] = ctrl.grip_closed[:half]
        for start in range(0, len(rows), half):
            batch = rows[start:start + half]
            n = len(batch)
            padded = np.pad(batch, (0, half - n), mode="edge")
            limit = np.pad(np.round(budget_s[start:start + n] / env.step_dt), (0, half - n), mode="edge")
            if args.twin:
                padded, limit = np.concatenate((padded, padded)), np.concatenate((limit, limit))
            limit = torch.as_tensor(limit, device=env.device).long()
            ticks = int(limit.max())
            ctrl.render = True
            env.reset()
            apply_grasp_start(env, ids, starts, torch.from_numpy(padded))
            ctrl.reset_worlds(ids)
            if execution:
                execution.reset(ids)
            layout = layout_term(env)
            rim = layout.box_center_w.clone()
            rim[:, 2] = origin[:, 2] + geo.box_bottom_z + geo.upper_box_size[2]
            task = TaskTracker(task_cfg, geo, layout.box_center_w.clone(), layout.goal_pos_w.clone(),
                               origin[:, 2], can.root_link_pos_w, env.step_dt)
            live = ids % half < n
            spoiled = torch.zeros(args.batch - half, dtype=torch.bool, device=env.device)  # twins that left their segment
            outcome = np.full(args.batch, "timeout", dtype="U24")
            end_step = limit.cpu().numpy().copy()
            # Sample s is the state after s control steps; valid[s] marks worlds still in their episode.
            wrist_pos = np.full((ticks + 1, args.batch, 3), np.nan, np.float32)
            pelvis_pos, can_pos = np.full_like(wrist_pos, np.nan), np.full_like(wrist_pos, np.nan)
            pelvis_yaw = np.full((ticks + 1, args.batch), np.nan, np.float32)
            held = np.zeros((ticks + 1, args.batch), bool)
            valid = np.zeros((ticks + 1, args.batch), bool)
            open_cmd = np.zeros((ticks, args.batch), bool)
            plans = np.full(((ticks + steps_e - 1) // steps_e, args.batch, fm.horizon, 3), np.nan, np.float32)
            unguided = np.full((len(plans), args.batch, args.prior_samples, 3), np.nan, np.float32)
            if probe:
                probe.start(len(plans))

            joints = np.full((ticks + 1, args.batch, 29) if args.record_joints else (0, args.batch, 29), np.nan, np.float16)
            # |actuator force| / force limit of the 29 body joints after every control step (--record-torque).
            torque = np.full((ticks + 1, args.batch, 29) if args.record_torque else (0, args.batch, 29), np.nan, np.float16)

            def record(s, mask):
                m = mask.cpu().numpy()
                valid[s] = m
                if args.record_joints:
                    joints[s, m] = robot.joint_pos[:, ctrl.body_ids][mask].cpu().numpy()
                if args.record_torque:
                    used = env.sim.data.actuator_force[:, torque_ids].abs() / torque_limit
                    torque[s, m] = used[mask].cpu().numpy()
                wrist_pos[s, m] = (robot.body_link_pos_w[:, wrist] - origin)[mask].cpu().numpy()
                pelvis_pos[s, m] = (robot.body_link_pos_w[:, ctrl.pelvis] - origin)[mask].cpu().numpy()
                pelvis_yaw[s, m] = yaw_of(robot.body_link_quat_w[:, ctrl.pelvis])[mask].cpu().numpy()
                can_pos[s, m] = (can.root_link_pos_w - origin)[mask].cpu().numpy()
                held[s] = (mask & contact()).cpu().numpy()

            feedback = torch.zeros(args.batch, 2, 3, device=env.device)
            pending = []  # the tracker's joint targets still on their way to the motors (--action-delay)
            record(0, live)
            if video is not None:
                args.video.mkdir(parents=True, exist_ok=True)
                video.open(args.video / f"ep{starts.episode_ids[batch[0]]:03d}_{args.phase}.mp4", round(1 / env.step_dt))
                plan0, filmed = None, True
            for i in range(ticks):
                k = i % steps_e
                if k == 0 and args.twin:
                    # Every decision the twins restart from their sources: what follows in a twin is the same
                    # plan executed from the same state without the motor change, delay and extra weight.
                    mirror()
                    if i == 0 and start == 0:
                        gap = (robot.body_link_pos_w[half:, wrist] - origin[half:]) - (robot.body_link_pos_w[:half, wrist] - origin[:half])
                        print(f"Twins: {half} worlds shadow {half}; wrist offset after the first copy "
                              f"{gap.norm(dim=-1).max().item():.2e} m", flush=True)
                    live = torch.cat((live[:half], live[:half]))
                    spoiled[:] = False
                if k == 0 and args.can_extra_weight:
                    wrench = torch.zeros(args.batch, 1, 3, device=env.device)
                    wrench[:half, 0, 2] = -9.81 * args.can_extra_weight
                    env.scene["can"].write_external_wrench_to_sim(wrench, torch.zeros_like(wrench))
                if k == 0 and demo:
                    recorded = demo.prediction([starts.episode_ids[r] for r in padded], [frames[r] + i for r in padded])
                    ctrl.set_plan(recorded)
                    if args.demo_wrists == "world":
                        ctrl.plan_pos[:, :, 3:5] = (recorded["wrist_pos_w"] + origin[:, None, None]).to(ctrl.plan_pos.dtype)
                        if args.wrist_feedback:
                            off = ctrl.plan_pos[:, 0, 3:5] - robot.body_link_pos_w[:, ctrl.wrists]
                            feedback = feedback + args.wrist_feedback * torch.nan_to_num(off)
                            feedback = feedback * (0.2 / feedback.norm(dim=-1, keepdim=True).clamp_min(0.2))
                        ctrl.tracker.set_plan(ctrl.tracker_targets().cpu().numpy().astype(np.float64),
                                              ctrl.plan_quat.cpu().numpy().astype(np.float64))
                elif k == 0:
                    cond = ctrl.encode()
                    if args.policy == "actor":
                        seen = cond.flatten(1)
                        if execution:
                            if i:  # the segment that just ended
                                execution.end(robot.body_link_pos_w[:, fb_points], robot.body_link_pos_w[:, fb_pelvis], live)
                            fed = execution.features().to(seen.dtype)
                            # --no-feedback: the actor sees the empty history of an episode's first decision.
                            seen = torch.cat((seen, torch.zeros_like(fed) if args.no_feedback else fed), -1)
                        mean, _ = actor.get_mean_and_std(seen, training=False)
                        action = mean.tanh()
                    else:  # the FM prior in the actor's parameterization, as before learning starts
                        action = torch.randn(args.batch, cfg["action_dim"], device=env.device).clamp(-scale, scale) / scale
                    latent = scale * action.reshape(args.batch, latent_frames, fm.action_dim)
                    for j in range(args.prior_samples):
                        # Where the FM alone (an unsteered noise) would send the right wrist from the same state.
                        free = torch.randn(args.batch, latent_frames, fm.action_dim, device=env.device).clamp(-scale, scale)
                        free = ctrl.sample(cond, free.expand(-1, fm.horizon, -1))["body_action_pred"]
                        free, _ = keypoints_to_world(free, robot.body_link_pos_w[:, ctrl.pelvis],
                                                     robot.body_link_quat_w[:, ctrl.pelvis])
                        unguided[i // steps_e, live.cpu().numpy(), j] = (
                            free[:, min(steps_e, fm.horizon - 1), 4] - origin)[live].cpu().numpy()
                    prediction = ctrl.sample(cond, latent.expand(-1, fm.horizon, -1))
                    if args.twin:  # the plan is relative to the pelvis, which a twin shares with its source
                        prediction = {key: torch.cat((value[:half], value[:half])) for key, value in prediction.items()}
                    ctrl.set_plan(prediction)
                    if execution:
                        execution.begin(robot.body_link_pos_w[:, fb_points], robot.body_link_pos_w[:, fb_pelvis],
                                        robot.body_link_quat_w[:, fb_pelvis], ctrl.plan_pos[:, reach, 1:5],
                                        ctrl.plan_pos[:, reach, 0])
                if k == 0:
                    m = live.cpu().numpy()
                    plans[i // steps_e, m] = (ctrl.plan_pos[:, :, 4] - origin[:, None])[live].cpu().numpy()
                    if probe:
                        probe.predict(i // steps_e)
                ctrl.render = k >= steps_e - fm.obs_horizon
                if demo and args.demo_interface == "motion":
                    clock.update(episodes=[starts.episode_ids[r] for r in padded], frames=[frames[r] + i for r in padded])
                cmd = ctrl.execute_plan()
                if args.action_delay:
                    # Step i applies the targets of step i - delay (the first ones until then).
                    pending.append(cmd[:, :29].clone())
                    late = pending[0] if len(pending) <= args.action_delay else pending.pop(0)
                    cmd[:half, :29] = late[:half]
                open_cmd[i] = (ctrl.commanded_width[:, 1] > task_cfg.release_opening).cpu().numpy()
                _, _, term, trunc, _ = env.step(cmd)
                if probe:
                    probe.record()
                auto = live & (term | trunc | ctrl.nonfinite)
                accounted = live & ~auto
                task.step(can.root_link_pos_w, can.root_link_quat_w,
                          ctrl.commanded_width[:, 1] > task_cfg.release_opening, accounted, contact())
                record(i + 1, accounted)
                if args.twin:
                    spoiled |= (auto | task.placed | task.toppled | task.thrown | ~accounted)[half:]
                    valid[i + 1, half:] &= ~spoiled.cpu().numpy()
                if video is not None and filmed:
                    if k == 0:
                        plan0 = ctrl.plan_pos[0].cpu().numpy()
                    err = np.linalg.norm(plan0[min(k + 1, len(plan0) - 1), 4] - robot.body_link_pos_w[0, wrist].cpu().numpy())
                    status = "placed" if task.placed[0] else "lifted" if task.lifted[0] else ""
                    video.frame(plan0, k, f"t={(i + 1) * env.step_dt:5.2f}s  wrist cmd err {100 * err:4.1f} cm  {status}")
                    filmed = bool(accounted[0])
                for label, event in (("env_termination", auto), ("placed", task.placed),
                                     ("toppled", task.toppled), ("thrown", task.thrown)):
                    ended = (live & event).cpu().numpy()
                    outcome[ended], end_step[ended] = label, i + 1
                    live = live & ~(live & event)
                live = live & (i + 1 < limit)
                if args.twin:
                    live = torch.cat((live[:half], live[:half]))
                if not live.any():
                    break
                if ctrl.render:
                    ctrl.push_history()
            if video is not None:
                video.close(outcome[0])
            np.savez_compressed(
                args.output / f"batch_{start:03d}.npz", rows=batch, episodes=np.asarray(starts.episode_ids)[batch],
                outcome=outcome[:n], end_step=end_step[:n], limit=limit[:n].cpu().numpy(),
                entered=task.entered[:n].cpu().numpy(), lifted=task.lifted[:n].cpu().numpy(),
                final_dist=task.final_dist[:n].cpu().numpy(),
                wrist=wrist_pos[:, :n], pelvis=pelvis_pos[:, :n], pelvis_yaw=pelvis_yaw[:, :n], can=can_pos[:, :n],
                held=held[:, :n], valid=valid[:, :n], open_cmd=open_cmd[:, :n], plans=plans[:, :n],
                rim=(rim - origin)[:n].cpu().numpy(), goal=(layout.goal_pos_w - origin)[:n].cpu().numpy(),
                step_dt=env.step_dt, execute_steps=steps_e, phase=args.phase, policy=args.policy,
                can_mass=args.can_mass, grip_friction=args.grip_friction, foot_friction=args.foot_friction,
                motor_strength=args.motor_strength, action_delay=args.action_delay,
                tracker_window=window, trained_window=trained_window,
                wrist_offset=np.asarray(args.wrist_offset), checkpoint=str(args.checkpoint), step=weights["step"],
                seed=args.seed, **(probe.arrays(n) if probe else {}),
                **({"unguided": unguided[:, :n]} if args.prior_samples else {}),
                **({"twin_wrist": wrist_pos[:, half:half + n], "twin_valid": valid[:, half:half + n]} if args.twin else {}),
                can_extra_weight=args.can_extra_weight, carry_lead=carry_lead, continue_frames=continue_frames,
                **({"joints": joints[:, :n]} if args.record_joints else {}),
                **({"torque": torque[:, :n], "torque_joints": np.asarray(torque_names)} if args.record_torque else {}))
            print(f"{start + n}/{len(rows)} episodes: {dict(zip(*np.unique(outcome[:n], return_counts=True)))}",
                  flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "logs/remote_ckpt/repeat_step4000.pt")
    p.add_argument("--fm", type=Path, default=ROOT / "downloads/5points_FM/fivepoints_fm.pt")
    p.add_argument("--tracker-release", type=Path, default=ROOT / "downloads/morphmimic-v0.1")
    p.add_argument("--fm-batch", type=int, default=8, help="Worlds per FM forward pass (bounds GPU memory)")
    p.add_argument("--tracker-weights", type=Path, help="Fine-tuned tracker weights replacing the release's")
    p.add_argument("--phase", choices=PHASES, default="PLACE_REACH")
    p.add_argument("--policy", choices=("actor", "prior", "demo"), default="actor")
    p.add_argument("--demo-wrists", choices=("pelvis", "world"), default="pelvis",
                   help="--policy demo: wrist targets placed at the robot's pelvis like the rest, or at the "
                   "recording's positions in the world")
    p.add_argument("--demo-interface", choices=("five", "motion"), default="five",
                   help="--policy demo: what the tracker reads of the recording: its five points, or its whole body "
                   "through the export's motion interface")
    p.add_argument("--carry-lead", type=float,
                   help="At every replanning, add this share of the gap between the wrist targets last sent and the "
                        "measured wrists to the new wrist targets (a continuous reference for the tracker). "
                        "Default: what the checkpoint was trained with; 0: off")
    p.add_argument("--continue-frames", type=int,
                   help="Pin a new plan's first frames to the unexecuted frames of the previous plan (chunk "
                        "continuation; the weight falls linearly to 0 at this frame). Default: the checkpoint's; 0: off")
    p.add_argument("--continue-strength", type=float, default=1.0, help="Weight of the pinning at the first frame")
    p.add_argument("--lead-limit", type=float, default=0.10, help="m: the largest carried gap per wrist")
    p.add_argument("--record-joints", action="store_true", help="Also store the 29 body joint positions of every step")
    p.add_argument("--record-torque", action="store_true",
                   help="Also store, for the 29 body joints and every step, |actuator force| / the force limit in effect")
    p.add_argument("--tracker-export", type=Path, help="Single-G1 export (policy.onnx and g1.json) run in place of "
                   "the release's policy")
    p.add_argument("--wrist-feedback", type=float, default=0.0, metavar="G",
                   help="--demo-wrists world: integral gain per decision of the wrist target correction (0: none)")
    p.add_argument("--demo-root", type=Path, default=ROOT / "data/residual_rl/can_pnp",
                   help="The demonstrations (LeRobot export with derived/keypoints_v1), for --policy demo")
    p.add_argument("--can-mass", type=float, default=0.1, help="kg (training: 0.1)")
    p.add_argument("--grip-friction", type=float, default=1.0, help="Finger-can sliding friction (training: 1.0)")
    p.add_argument("--foot-friction", type=float, default=0.6, help="Foot-floor sliding friction (training: 0.6)")
    p.add_argument("--motor-strength", type=float, default=1.0,
                   help="Scale of the body actuators' gains and force limits (training: 1.0)")
    p.add_argument("--twin", action="store_true",
                   help="The second half of --batch shadows the first: every decision a twin takes its source's "
                        "state and plan and executes it without the motor change, the delay and the extra weight")
    p.add_argument("--can-extra-weight", type=float, default=0.0, metavar="KG",
                   help="A downward force of this many kg on the can (the load as the trainings randomize it)")
    p.add_argument("--prior-samples", type=int, default=0, metavar="K",
                   help="At every decision also record where K unsteered FM plans would send the right wrist")
    p.add_argument("--no-feedback", action="store_true",
                   help="An actor trained with execution feedback gets an empty feedback history at every decision")
    p.add_argument("--action-delay", type=int, default=0, metavar="STEPS",
                   help="Control steps (20 ms each) by which the tracker's joint targets reach the motors late "
                        "(training: 0). The gripper command is not delayed")
    p.add_argument("--tracker-window", choices=("trained", "other", "official", "spread"), default="trained",
                   help="other: the window the checkpoint was not trained with")
    p.add_argument("--wrist-offset", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("F", "L", "U"),
                   help="Bias (m, forward / left / up of the pelvis yaw) on the wrist targets the tracker receives")
    p.add_argument("--world-model", type=Path, help="MorphMimic G1 training checkpoint whose world model predicts "
                   "every decision")
    p.add_argument("--world-model-source", type=Path, default=ROOT.parent / "morphmimic/src",
                   help="src directory of that checkpoint's MorphMimic checkout")
    p.add_argument("--episodes", type=int, default=128)
    p.add_argument("--episode-set", choices=("all", "val", "train"), default="all",
                   help="val: only the twelve episodes held out of every training (can_pnp.starts.VAL_EPISODES)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seconds", type=float, default=30.0, help="Cap on the time budget (training: 30)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--video", type=Path, help="Write an MP4 of world 0 of every batch into this directory")
    p.add_argument("--video-trace", type=Path,
                   help="Store what --video would draw of world 0 into this directory instead (no renderer "
                        "needed; experiments/render_trace.py makes the MP4s elsewhere)")
    p.add_argument("--video-label", help="Caption prefix of the videos (default: the checkpoint name)")
    args = p.parse_args()
    if args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
    evaluate(args)
