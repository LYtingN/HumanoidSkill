"""Five-point FM plans tracked by the official v0.1 human/five ONNX policy in N mjlab worlds.

All worlds replan together every ``execute_steps`` control steps. The tracker keeps per-world
proprioception history and reference frames in batched NumPy (the release's PolicyRunner
computations over a leading world axis) and runs one batched ONNX inference per control step. With one world it reproduces
:class:`hskill.s0.official_five.OfficialFiveController` driven by explicit FM noise.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mjlab.utils.lab_api.math import quat_apply_inverse

from deploy.sim2sim.human import HUMAN_SPINE3, _UNDO, _anchor, split_frames
from deploy.sim2sim.obs import (GOAL_K, PROPRIO_DIM, axis_angle_quat, quat_apply_inverse as np_rotate_back, quat_inv,
                                quat_mul, rot6d, yaw_quat)
from deploy.sim2sim.policy_node import PolicyRunner, pruned
from humanoid_diffusion.keypoints import KP_NAMES as FM_POINTS, keypoints_to_world, matrix_from_quat
from humanoid_diffusion.model import load_policy

from hskill.embodiment import g1_aloha as C
from hskill.s0.controller import DiffusionObservations, gripper_opening, gripper_q
from hskill.s0.official_five import HumanFiveReference
from hskill.s0.onnx_torch import OnnxTorch

PREVIEW_FRAMES = 10


def human_features_batch(windows, mask):
    """`deploy.sim2sim.human.human_features` of windows [N, K, 168] -> [N, K * 24 * 9]."""
    pos, quat = split_frames(windows)
    a = _anchor(mask)
    yaw = yaw_quat(quat[:, 0, a])[:, None, None]
    origin = np.stack([pos[:, 0, a, 0], pos[:, 0, a, 1], np.zeros(len(pos))], -1)[:, None, None]
    pos = np_rotate_back(yaw, pos - origin)
    return np.concatenate([pos, rot6d(quat_mul(quat_inv(yaw), quat))], -1).reshape(len(windows), -1)


def heading_features_batch(robot_quat, windows, mask):
    """`deploy.sim2sim.human.heading_features` of torso orientations [N, 4] and windows [N, K, 168]."""
    _, quat = split_frames(windows)
    slot = HUMAN_SPINE3 if mask[HUMAN_SPINE3] else _anchor(mask)
    rel = quat_mul(quat_inv(robot_quat)[:, None], quat_mul(quat[:, :, slot], _UNDO))
    return rot6d(rel).reshape(len(windows), -1)


# Torch copies of the release's NumPy quaternion helpers (deploy.sim2sim.obs), any leading dims, wxyz.
def _t_quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), -1)


def _t_quat_inv(q):
    conj = q * q.new_tensor([1.0, -1.0, -1.0, -1.0])
    return conj / (q * q).sum(-1, keepdim=True).clamp_min(1e-9)


def _t_rotate_back(q, v):
    """Rotate ``v`` by the inverse of the unit quaternion ``q`` (broadcast)."""
    w, xyz = q[..., :1], q[..., 1:]
    xyz, v = torch.broadcast_tensors(xyz, v)
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v - w * t + torch.linalg.cross(xyz, t, dim=-1)


def _t_yaw_quat(q):
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zero = torch.zeros_like(yaw)
    return torch.stack((torch.cos(yaw / 2.0), zero, zero, torch.sin(yaw / 2.0)), -1)


def _t_rot6d(q):
    r, i, j, k = q.unbind(-1)
    s = 2.0 / (q * q).sum(-1)
    return torch.stack((1 - s * (j * j + k * k), s * (i * j - k * r), s * (i * j + k * r), 1 - s * (i * i + k * k),
                        s * (i * k - j * r), s * (j * k + i * r)), -1)


def human_features_torch(windows, mask):
    """:func:`human_features_batch` on the device: windows [..., K, 168] -> [..., K * 24 * 9]."""
    frames = windows.unflatten(-1, (24, 7))
    pos, quat = frames[..., :3], frames[..., 3:]
    a = _anchor(mask)
    yaw = _t_yaw_quat(quat[..., 0, a, :])[..., None, None, :]
    origin = torch.stack((pos[..., 0, a, 0], pos[..., 0, a, 1], torch.zeros_like(pos[..., 0, a, 0])), -1)[..., None, None, :]
    pos = _t_rotate_back(yaw, pos - origin)
    rot = _t_rot6d(_t_quat_mul(_t_quat_inv(yaw), quat))
    return torch.cat((pos, rot), -1).flatten(-3)


def heading_features_torch(robot_quat, slot_quat):
    """:func:`heading_features_batch` on the device from the heading slot's orientations [N, K, 4]."""
    undo = slot_quat.new_tensor(_UNDO)
    rel = _t_quat_mul(_t_quat_inv(robot_quat)[:, None], _t_quat_mul(slot_quat, undo))
    return _t_rot6d(rel).flatten(-2)


def motion_goal_torch(torso, q, qd, anchor_pos, anchor_quat, pelvis_pos, pelvis_quat):
    """`morphmimic.model.rewards_torch.goal_features` (anchor "reference") on the device.

    Robot torso orientations [N, 4]; K future reference frames: joints and joint velocities [N, K, 29], torso
    positions and orientations [N, K, 3 / 4]; the pelvis pose of the first of them [N, 3 / 4] -> [N, K * 67].
    """
    yaw = _t_yaw_quat(pelvis_quat)[:, None]
    origin = torch.cat((pelvis_pos[:, :2], torch.zeros_like(pelvis_pos[:, :1])), -1)[:, None]
    pos = _t_rotate_back(yaw, anchor_pos - origin)
    rot = _t_rot6d(_t_quat_mul(_t_quat_inv(torso)[:, None], anchor_quat))
    return torch.cat((q, qd, pos, rot), -1).flatten(1)


def anchor_quat_batch(robot, imu_quat, q):
    """`Robot.anchor_quat` of IMU orientations [N, 4] and native joint positions [N, J]."""
    n = len(q)
    rel = np.zeros((n, len(robot.fk_parent), 4))
    for b, parent in enumerate(robot.fk_parent):
        rot = (np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0]), (n, 4)) if parent < 0
               else quat_mul(rel[:, parent], robot.fk_quat[b]))
        for joint, axis, ref in robot.fk_joints[b]:
            rot = quat_mul(rot, axis_angle_quat(np.asarray(axis), q[:, joint] - ref))
        rel[:, b] = rot
    root = quat_mul(imu_quat, quat_inv(rel[:, robot.fk_imu]))
    return quat_mul(root, rel[:, robot.fk_anchor])


class BatchedHumanFive:
    """The v0.1 PolicyRunner's human/five inputs for N robots at once, one ONNX call per step.

    Reproduces per-world ``PolicyRunner(..., interface="human", human_points="five")`` with a
    :class:`HumanFiveReference` of the same ``window`` (official: plan frames k+1 .. k+10 at
    execution step k; spread: the legacy held frames). Every world replans at the same step.
    """

    def __init__(self, release: Path, n: int, execute_steps: int, horizon: int, device="cpu", window="official",
                 weights=None, export=None):
        # ``export``: a single-G1 export (policy.onnx and g1.json) instead of the release's g1_amber policy.
        name = "g1_amber" if export is None else "g1"
        export = release / "morphmimic_policy" if export is None else Path(export)
        self.export, self.robot_name = export, name
        tracked = json.loads((export / f"{name}.json").read_text())["robot"]["tracked_bodies"]
        stand = release / "source/deploy/vr_teleop/gmr_configs/stand.json"
        # One reference converts every world's frames: its update is independent per frame.
        self.reference = HumanFiveReference(stand, tracked, execute_steps, horizon=horizon, window=window)
        self.plan_frames = None
        self.k = self.selected = 0  # execution step within the plan; step whose window is loaded
        self.runner = PolicyRunner(export, name, self.reference, interface="human", human_points="five")
        self.robot, self.n = self.runner.robot, n
        self.mask = self.runner.point_mask
        self.length = self.runner.history.length
        self.history = np.zeros((n, self.length, PROPRIO_DIM), np.float32)
        self.fresh = np.ones(n, bool)
        self.last_action = np.zeros((n, 29))
        self.windows = self.features = None
        self.default_canonical = self.robot.to_canonical(self.robot.default_joint_pos)
        # On a GPU the ONNX graph runs in PyTorch: onnxruntime on the CPU dominates otherwise.
        self.graph = None
        if torch.device(device).type != "cpu":
            import onnx

            model = pruned(onnx.load(export / "policy.onnx"), "action_human")
            model = onnx.load_from_string(model) if isinstance(model, (bytes, bytearray)) else model
            self.graph = OnnxTorch(model, device)
            self.constants = {k: torch.as_tensor(v, device=device) for k, v in self.runner.inputs.items()}
            self.device_features = None
        # Fine-tuned policy weights (experiments/train_s0_fivepoint.py) replace the release's by name. A list
        # gives one tracker per entry ("released" or None: the release's weights); world i runs entry i % len.
        self.graphs, self.groups = None, None
        if isinstance(weights, (list, tuple)):
            if self.graph is None:
                raise ValueError("Fine-tuned tracker weights need the tracker on a GPU")
            self.graphs = []
            for entry in weights:
                graph = OnnxTorch(model, device)
                if entry not in (None, "released"):
                    graph.load_weights(torch.load(entry, map_location="cpu", weights_only=True)["tracker"])
                self.graphs.append(graph)
            ids = torch.arange(n, device=device)
            self.groups = [ids[ids % len(weights) == k] for k in range(len(weights))]
            self.graph = self.graphs[0]
        elif weights is not None:
            if self.graph is None:
                raise ValueError("Fine-tuned tracker weights need the tracker on a GPU")
            self.graph.load_weights(torch.load(weights, map_location="cpu", weights_only=True)["tracker"])
        # The export's motion interface (the full-reference teacher of the five-point student), see
        # enable_motion. ``motion``, when set, is called with the torso orientations [N, 4] and returns the
        # motion goal [N, 670]; the tracker then acts on it instead of the human goal.
        self.motion = self.motion_graph = None
        # Training hook: called as policy(feeds, action) with the graph's device inputs and its action [N, 29];
        # the action it returns is executed (and becomes the tracker's observed last action).
        self.policy = None

    def enable_motion(self):
        """Load the export's ``action_motion`` graph (GPU tracker only)."""
        import onnx

        model = pruned(onnx.load(self.export / "policy.onnx"), "action_motion")
        model = onnx.load_from_string(model) if isinstance(model, (bytes, bytearray)) else model
        self.motion_graph = OnnxTorch(model, self.graph.device)
        inputs = json.loads((self.export / f"{self.robot_name}.json").read_text())["inputs"]
        self.motion_constants = {k: torch.as_tensor(np.asarray(v, np.float32), device=self.graph.device)
                                 for k, v in inputs.items() if k in self.motion_graph.inputs}

    def reset(self, ids):
        self.fresh[ids] = True
        self.last_action[ids] = 0.0

    def set_plan(self, pos, quat):
        """World keypoint plans [N, H, 5, 3] and [N, H, 5, 4] (NumPy)."""
        n, h = pos.shape[:2]
        self.k = 0
        if self.graph is not None:
            # On the device: retarget only the plan frames some window reads, then build the goal features of
            # every execution step's window at once (the official window slides every step).
            ref = self.reference
            steps = range(ref.execute_steps) if ref.window_mode == "official" else [0]
            idx = np.stack([ref.window_indices(k) for k in steps])  # [W, K]
            need = np.unique(idx)
            ref.update(pos[:, need].reshape(n * len(need), 5, 3), quat[:, need].reshape(n * len(need), 5, 4))
            device = self.graph.device
            frames = torch.as_tensor(ref.frames.reshape(n, len(need), -1), device=device, dtype=torch.float64)
            windows = frames[:, torch.as_tensor(np.searchsorted(need, idx), device=device)]  # [N, W, K, 168]
            self.window_features = human_features_torch(windows, self.mask).float()  # [N, W, K * 216]
            slot = HUMAN_SPINE3 if self.mask[HUMAN_SPINE3] else _anchor(self.mask)
            self.window_slot_quat = windows.unflatten(-1, (24, 7))[..., slot, 3:]  # [N, W, K, 4]
            self.device_features = self.window_features[:, 0]
            return
        self.reference.update(pos.reshape(n * h, 5, 3), quat.reshape(n * h, 5, 4))
        self.plan_frames = self.reference.frames.reshape(n, h, -1)
        self._select(0)

    def _select(self, k):
        """Load the human goal window of execution step ``k``."""
        self.windows = self.plan_frames[:, self.reference.window_indices(k)]
        self.features = human_features_batch(self.windows, self.mask).astype(np.float32)
        if self.graph is not None:
            self.device_features = torch.as_tensor(self.features, device=self.graph.device)
        self.selected = k

    def step(self, imu, gyro, q, dq):
        """Native joint targets [N, J] for IMU orientations [N, 4], gyros [N, 3] and joints [N, J]."""
        robot, n = self.robot, self.n
        on_device = self.graph is not None
        if on_device:
            w = min(self.k, self.window_features.shape[1] - 1)
            self.device_features = self.window_features[:, w]
        elif self.reference.window_mode == "official" and self.selected != self.k:
            self._select(self.k)
        self.k += 1
        quat = imu / np.linalg.norm(imu, axis=-1, keepdims=True)
        gravity = np_rotate_back(quat, np.array([0.0, 0.0, -1.0]))
        frame = np.concatenate([robot.to_canonical(q) - self.default_canonical, robot.to_canonical_delta(dq),
                                gyro, gravity, self.last_action], -1).astype(np.float32)
        self.history = np.concatenate([self.history[:, 1:], frame[:, None]], 1)
        self.history[self.fresh] = frame[self.fresh, None]
        self.fresh[:] = False
        torso = anchor_quat_batch(robot, quat, q)
        if not on_device:
            feeds = {"obs_history": self.history.reshape(n, -1), **self._masks(),
                     "human_heading": heading_features_batch(torso, self.windows, self.mask).astype(np.float32)}
            feeds.update(self.runner.inputs, goal_human=self.features)
            action = self.runner.session.run(["action_human"], feeds)[0].astype(np.float64)
        else:
            device = self.graph.device
            history, torso_t = torch.as_tensor(self.history, device=device), torch.as_tensor(torso, device=device)
            if self.motion is not None:
                feeds = {"obs_history": history.reshape(n, -1), "goal_motion": self.motion(torso_t).float(),
                         **self.motion_constants}
                action = self.motion_graph.run(["action_motion"], feeds)[0]
            else:
                feeds = self.device_feeds(history, torso_t.double(), w)
                action = self.device_action(feeds)
            if self.policy is not None:
                action = self.policy(feeds, action)
            action = action.double().cpu().numpy()
        self.last_action = action
        delta = np.zeros((n, robot.num_native))
        delta[:, robot.perm] = robot.sign * action * robot.action_scale[robot.perm]
        return robot.default_joint_pos + delta

    def _masks(self):
        n = self.n
        return {"human_point_mask": np.broadcast_to(self.mask, (n, len(self.mask))).copy(),
                "human_frame_mask": np.ones((n, GOAL_K), bool), "human_heading_mask": np.ones(n, bool)}

    def device_feeds(self, history, torso, w):
        """The graph's inputs on the device: proprioception histories [N, L, 93] (oldest first), torso
        orientations [N, 4] (float64) and the goal window of execution step ``w`` of the current plan."""
        device = self.graph.device
        w = min(w, self.window_features.shape[1] - 1)
        feeds = {"obs_history": history.reshape(self.n, -1),
                 **{k: torch.as_tensor(v, device=device) for k, v in self._masks().items()},
                 "human_heading": heading_features_torch(torso, self.window_slot_quat[:, w]).float()}
        feeds.update(self.constants, goal_human=self.window_features[:, w])
        return feeds

    def device_action(self, feeds):
        """Actions [N, 29] of the tracker (or of each world's tracker of the pool) for :meth:`device_feeds`."""
        if self.graphs is None:
            return self.graph.run(["action_human"], feeds)[0]
        action = torch.empty(self.n, 29, device=self.graph.device)
        for graph, rows in zip(self.graphs, self.groups):
            part = {k: (v[rows] if v.dim() and v.shape[0] == self.n else v) for k, v in feeds.items()}
            action[rows] = graph.run(["action_human"], part)[0]
        return action


class BatchedOfficialFive(DiffusionObservations):
    def __init__(self, env, fm_path: Path, release: Path = Path("downloads/morphmimic-v0.1"), fm_batch: int = 256,
                 tracker_device=None, gripper_hysteresis=(0.02, 0.05), wrist_height_bias=None,
                 tracker_window="official", tracker_weights=None, tracker_export=None, carry_lead=0.0, lead_limit=0.10,
                 continue_frames=0, continue_strength=1.0, command_drift=0.0, drift_hold=(1, 6)):
        self.env = env
        # Command drift (for training the tracker): every plan's wrist targets are moved by an offset per wrist,
        # up to command_drift m horizontally and half of it vertically, drawn anew after a random number of
        # decisions in drift_hold (inclusive; 0.16 s each). The offset is part of the plan (plan_pos), so a
        # tracker rewarded for realizing the plan is rewarded for going where it is told from wherever it is,
        # not for following a reference that starts at its hands. 0: off.
        self.command_drift, self.drift_hold = command_drift, drift_hold
        # Chunk continuation: a new plan's first continue_frames frames are pinned to the frames of the previous
        # plan that were not executed (inpainted in the sampler; the weight falls linearly from
        # continue_strength at frame 0 to 0 at frame continue_frames), so the tracker's reference does not
        # restart at the measured body at every decision. The five points' poses are pinned, the grippers are
        # not. 0: every plan is sampled afresh.
        self.continue_frames, self.continue_strength = continue_frames, continue_strength
        # A tracker follows a reference that runs on its own clock and keeps a standing gap to it; a plan that
        # restarts at the measured body every decision throws that gap away. With carry_lead > 0 the gap between
        # the wrist targets last sent and the measured wrists, at the moment of replanning (times carry_lead,
        # at most lead_limit m), is added to the new plan's wrist targets, so the tracker sees one continuous
        # reference. The plan itself (plan_pos) is unchanged. 0: targets as planned.
        self.carry_lead, self.lead_limit = carry_lead, lead_limit
        self.tracker_window = tracker_window
        # The v0.1 tracker's steady wrist height error grows with how high the hand is held:
        # error ~ c0 + c1 * h (m), h the target wrist height above the target pelvis. With (c0, c1)
        # the tracker receives wrist targets lowered by that error, i.e. raised when c1 h dominates.
        # The FM plan itself (plan_pos) is unchanged. None: targets as planned.
        self.wrist_height_bias = wrist_height_bias
        self.fm_batch = fm_batch  # worlds per FM forward pass; bounds peak memory
        self.fm, config = load_policy(fm_path, device=env.device)
        ds = config["dataset"]
        self.dynamic = config["model"].get("policy_type") == "dynamic_fm"
        if (self.fm.action_dim != (37 if self.dynamic else 47) or tuple(ds["feature_names"]["observation.state"]) != C.BODY_JOINT_NAMES
                or tuple(FM_POINTS) != ("pelvis", "left_ankle", "right_ankle", "left_wrist", "right_wrist")
                or self.fm.horizon < self.fm.execute_steps + PREVIEW_FRAMES - 1):
            raise ValueError("Incompatible FM, preview horizon or G1 joint/keypoint layout")
        super().__init__(env, self.fm.obs_horizon, ds["image_size"], "head_camera")
        self.condition_tokens = self.fm.n_tokens + int(self.dynamic)  # Dynamic-FM appends a state token.
        self.visual_features = None
        if self.dynamic:
            from hskill.s0.dynamic_reference import DynamicReference
            self.reference = DynamicReference(env.sim.mj_model, env.device, env.step_dt)
        self.n = env.num_envs
        self.tracker = BatchedHumanFive(release, self.n, self.fm.execute_steps, self.fm.horizon,
                                        device=tracker_device or env.device, window=tracker_window,
                                        weights=tracker_weights, export=tracker_export)
        robot = self.tracker.robot
        self.action_term = env.action_manager.get_term("joint_pos")
        if robot.native_joint_names != C.BODY_JOINT_NAMES or tuple(self.action_term.target_names) != C.BODY_JOINT_NAMES:
            raise ValueError("Official G1 joint order differs from the scene action order")
        if not np.isclose(env.step_dt, robot.control_dt):
            raise ValueError("Scene and ONNX policy control rates differ")
        # The FM was trained under BF16 autocast (config precision: bf16); infer the same way.
        self.precision = torch.autocast(device_type=torch.device(env.device).type, dtype=torch.bfloat16)
        # Only the last obs_horizon frames of a plan reach the next decision: other control steps
        # may skip camera rendering (contacts and dynamics do not depend on it).
        self.render = True
        sense = env.sim.sense

        def gated_sense():
            if self.render:
                sense()
        env.sim.sense = gated_sense
        # The demonstrations command the right gripper fully open or closed only; the FM regresses
        # that binary command and drifts between the two while carrying. With hysteresis the
        # right gripper closes below the first width (m), reopens above the second and otherwise
        # keeps its state; the command is then the binary one of the data. None: raw FM widths.
        self.gripper_hysteresis = gripper_hysteresis
        self.grip_closed = torch.zeros(self.n, dtype=torch.bool, device=env.device)
        self.commanded_width = None
        self.nonfinite = torch.zeros(self.n, dtype=torch.bool, device=env.device)
        self.bad_plan = torch.zeros(self.n, dtype=torch.bool, device=env.device)
        self.offset = 0
        self.plan_pos = None
        self.lead = torch.zeros(self.n, 2, 3, device=env.device)
        self.drift = torch.zeros(self.n, 2, 3, device=env.device)
        self.drift_left = torch.zeros(self.n, dtype=torch.long, device=env.device)
        self.sent, self.sent_valid = None, torch.zeros(self.n, dtype=torch.bool, device=env.device)
        if carry_lead:
            from humanoid_diffusion.keypoints import KP_BODY_NAMES

            self.wrist_bodies = [self.robot.body_names.index(name) for name in KP_BODY_NAMES[3:5]]
        print(f"Loaded {fm_path.name} and v0.1 action_human ({self.tracker.robot_name} of {self.tracker.export}, five "
              f"slots, {tracker_window} window) for {self.n} worlds", flush=True)

    # ------------------------------------------------------------------ episodes

    @torch.no_grad()
    def reset_worlds(self, ids: torch.Tensor):
        """Start the tracker state and FM observation history of worlds ``ids`` afresh."""
        self.tracker.reset(ids.cpu().numpy())
        self.lead[ids] = 0.0
        self.sent_valid[ids] = False
        self.drift_left[ids] = 0
        # A start with the fingers on the can (measured width below fully open) is a closed gripper.
        measured = gripper_opening(self.robot.data.joint_pos[:, self.gripper_ids])[:, 1]
        self.grip_closed[ids] = measured[ids] < C.GRIPPER_OPEN_WIDTH - 0.005
        image, state = self.diffusion_image(), self.diffusion_state()
        if self.history is None:
            self.history = (image[:, None].repeat(1, self.obs_horizon, 1, 1, 1),
                            state[:, None].repeat(1, self.obs_horizon, 1))
        else:
            # Only the reset worlds: the others keep their frames (no control step has passed).
            images, states = self.history
            images[ids] = image[ids, None]
            states[ids] = state[ids, None]

    def push_history(self):
        """Append this control step's frame for every world."""
        return self._push_history(torch.zeros(self.n, dtype=torch.bool, device=self.env.device))

    # ------------------------------------------------------------------ planning

    @torch.no_grad()
    def encode(self, ids=None):
        images, states = self.history
        if ids is not None:
            images, states = images[ids], states[ids]
        with self.precision:
            if self.dynamic:
                features = torch.cat([self.fm.encode_visual(images[i:i + self.fm_batch])
                                      for i in range(0, len(images), self.fm_batch)])
                if self.visual_features is None:
                    self.visual_features = features.new_empty(self.n, *features.shape[1:])
                self.visual_features[slice(None) if ids is None else ids] = features
                return self.fm.condition_visual(features, states).float()
            return torch.cat([self.fm.encode(images[i:i + self.fm_batch], states[i:i + self.fm_batch]).float()
                              for i in range(0, len(images), self.fm_batch)])

    @torch.no_grad()
    def sample(self, cond, noise, context_timestep=None):
        with self.precision:
            if context_timestep is not None:
                if not self.dynamic or not self.fm.context_smoothing:
                    raise ValueError("CSP control requires a Dynamic-FM CSP checkpoint")
                cond = self.fm.condition_visual(self.visual_features, self.history[1], context_timestep).float()
            if self.continue_frames and self.sent is not None and bool(self.sent_valid.any()):
                known, weight = self.continuation()
                parts = [self.sample_continued(cond[i:i + self.fm_batch], noise[i:i + self.fm_batch],
                                               known[i:i + self.fm_batch], weight[i:i + self.fm_batch])
                         for i in range(0, len(cond), self.fm_batch)]
            else:
                parts = [self.fm.sample(cond[i:i + self.fm_batch], noise=noise[i:i + self.fm_batch])
                         for i in range(0, len(cond), self.fm_batch)]
        return {k: torch.cat([part[k] for part in parts]) for k in parts[0]}

    def continuation(self):
        """What the previous plan still holds, as the sampler's normalized actions [N, H, A], and how firmly each
        entry of a new plan is pinned to it [N, H, A] (0: free)."""
        fm, data = self.fm, self.robot.data
        if self.dynamic:
            raise ValueError("Chunk continuation is implemented for the five-point FM only")
        n, horizon, done = self.n, fm.horizon, self.offset
        left = max(min(horizon - done, self.continue_frames), 0)
        pos = data.body_link_pos_w[:, self.pelvis]
        w, x, y, z = F.normalize(data.body_link_quat_w[:, self.pelvis], dim=-1).unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s, zero, one = yaw.cos(), yaw.sin(), torch.zeros_like(yaw), torch.ones_like(yaw)
        heading_inv = torch.stack([c, s, zero, -s, c, zero, zero, zero, one], -1).reshape(n, 3, 3)
        offset = torch.cat([pos[:, :2], torch.zeros_like(pos[:, 2:3])], -1)
        known = torch.zeros(n, horizon, fm.action_dim, device=pos.device)
        weight = torch.zeros_like(known)
        if left:
            old_pos, old_quat = self.plan_pos[:, done:done + left], self.plan_quat[:, done:done + left]
            local = torch.einsum("bij,bhkj->bhki", heading_inv, old_pos - offset[:, None, None, :])
            rotation = heading_inv[:, None, None] @ matrix_from_quat(old_quat)
            body = torch.cat((local, rotation[..., :, :2].reshape(n, left, 5, 6)), -1).reshape(n, left, 45)
            center, scale = fm.action_center.reshape(-1)[:45], fm.action_scale.reshape(-1)[:45]
            known[:, :left, :45] = torch.nan_to_num((body.float() - center) / scale)
            ramp = self.continue_strength * (1 - torch.arange(left, device=pos.device) / self.continue_frames)
            weight[:, :left, :45] = ramp[None, :, None] * self.sent_valid[:, None, None]
        return known, weight

    def sample_continued(self, cond, noise, known, weight):
        """``fm.sample`` with the pinned entries held on the straight path from the noise to ``known``."""
        fm = self.fm
        sample, start, steps = noise.float(), noise.float(), fm.inference_steps
        for index in range(steps):
            sample = sample + weight * (torch.lerp(start, known, index / steps) - sample)
            time = torch.full((len(cond),), index * fm.time_scale / steps, device=cond.device, dtype=torch.float32)
            sample = sample + fm.dit(sample, time, cond=cond).float() / steps
        return fm._action_result(sample + weight * (known - sample))

    @torch.no_grad()
    def set_plan(self, prediction):
        data = self.robot.data
        pred, grip = prediction["body_action_pred"], prediction["gripper_width_pred"]
        pelvis_pos, pelvis_quat = data.body_link_pos_w[:, self.pelvis], data.body_link_quat_w[:, self.pelvis]
        # Worlds with a nonfinite plan or pelvis pose plan from finite stand-ins; execute_plan
        # flags them so the caller ends their episodes.
        self.bad_plan = ~(torch.isfinite(pred).flatten(1).all(-1) & torch.isfinite(grip).flatten(1).all(-1)
                          & torch.isfinite(pelvis_pos).all(-1) & torch.isfinite(pelvis_quat).all(-1)
                          & (pelvis_quat.norm(dim=-1) > 1e-8))
        if self.dynamic:
            rotation = prediction["root_rotation_pred"]
            measured = data.joint_pos[:, self.body_ids]
            self.bad_plan |= ~(torch.isfinite(rotation).flatten(1).all(-1) & torch.isfinite(measured).all(-1))
        if self.bad_plan.any():
            b = self.bad_plan
            pred = torch.where(b[:, None, None], torch.zeros_like(pred), pred)
            grip = torch.where(b[:, None, None], torch.zeros_like(grip), grip)
            pelvis_pos = torch.where(b[:, None], torch.zeros_like(pelvis_pos), pelvis_pos)
            pelvis_quat = torch.where(b[:, None], torch.tensor([1., 0., 0., 0.], device=pelvis_quat.device,
                                                               dtype=pelvis_quat.dtype), pelvis_quat)
        if self.carry_lead and self.sent is not None:
            gap = self.sent[:, min(self.offset, self.sent.shape[1] - 1), 3:5] - data.body_link_pos_w[:, self.wrist_bodies]
            gap = torch.nan_to_num(gap, nan=0.0, posinf=0.0, neginf=0.0)
            gap = gap * (self.lead_limit / gap.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
            self.lead = torch.where(self.sent_valid[:, None, None], self.carry_lead * gap, torch.zeros_like(gap))
        if self.dynamic:
            identity = rotation.new_tensor([1., 0., 0., 1., 0., 0.])
            rotation = torch.where(self.bad_plan[:, None, None], identity, rotation)
            measured = torch.where(self.bad_plan[:, None], torch.zeros_like(measured), measured)
            self.plan_pos, self.plan_quat = self.reference.plan(pred, rotation, pelvis_pos, pelvis_quat, measured)
        else:
            self.plan_pos, self.plan_quat = keypoints_to_world(pred, pelvis_pos, pelvis_quat)
        if self.command_drift:
            due = self.drift_left <= 0
            angle = 2 * torch.pi * torch.rand(self.n, 2, device=pred.device)
            radius = self.command_drift * torch.rand(self.n, 2, device=pred.device).sqrt()
            fresh = torch.stack((radius * angle.cos(), radius * angle.sin(),
                                 self.command_drift * (torch.rand(self.n, 2, device=pred.device) - 0.5)), -1)
            self.drift = torch.where(due[:, None, None], fresh, self.drift)
            low, high = self.drift_hold
            self.drift_left = torch.where(due, torch.randint(low, high + 1, (self.n,), device=pred.device), self.drift_left) - 1
            self.plan_pos = self.plan_pos.clone()
            self.plan_pos[:, :, 3:5] += self.drift[:, None].to(self.plan_pos.dtype)
        self.grip = grip
        self.offset = 0
        self.sent = self.tracker_targets()
        self.sent_valid[:] = True
        self.tracker.set_plan(self.sent.cpu().numpy().astype(np.float64),
                              self.plan_quat.cpu().numpy().astype(np.float64))

    def tracker_targets(self):
        """Five-point positions sent to the tracker: the plan, with the wrist height pre-compensation."""
        pos = self.plan_pos
        if self.carry_lead:
            pos = pos.clone()
            pos[:, :, 3:5] += self.lead[:, None].to(pos.dtype)
        if self.wrist_height_bias is None:
            return pos
        c0, c1 = self.wrist_height_bias
        pos = pos.clone()
        wrists = pos[..., 3:5, 2]  # FM points: pelvis, ankles, left wrist, right wrist
        pos[..., 3:5, 2] = wrists - (c0 + c1 * (wrists - pos[..., :1, 2]))
        return pos

    # ------------------------------------------------------------------ control

    @torch.no_grad()
    def body_action(self):
        data = self.robot.data
        imu_t = data.body_link_quat_w[:, self.pelvis]
        gyro_t = quat_apply_inverse(imu_t, data.body_link_ang_vel_w[:, self.pelvis])
        imu, gyro = imu_t.cpu().numpy().astype(np.float64), gyro_t.cpu().numpy().astype(np.float64)
        q = data.joint_pos[:, self.body_ids].cpu().numpy().astype(np.float64)
        dq = data.joint_vel[:, self.body_ids].cpu().numpy().astype(np.float64)
        target = self.tracker.step(imu, gyro, q, dq)
        angles = torch.as_tensor(target, device=imu_t.device, dtype=imu_t.dtype)
        # Native target angles; mjlab applies its own scale and offset.
        return (angles - self.action_term.offset) / self.action_term.scale

    def gripper_width(self):
        """Left and right gripper width commands (m) of this control step."""
        width = self.grip[:, self.offset].clone()
        if self.gripper_hysteresis is not None:
            close, reopen = self.gripper_hysteresis
            right = width[:, 1]
            self.grip_closed = torch.where(right < close, True, torch.where(right > reopen, False, self.grip_closed))
            width[:, 1] = torch.where(self.grip_closed, 0.0, C.GRIPPER_OPEN_WIDTH)
        return width

    @torch.no_grad()
    def execute_plan(self):
        self.commanded_width = self.gripper_width()
        command = torch.cat((self.body_action(), gripper_q(self.commanded_width)), dim=-1)
        # A world with a nonfinite command (a NaN plan or state) gets a neutral command instead;
        # the caller ends its episode. One such world must not stop the other lockstep worlds.
        self.nonfinite = ~torch.isfinite(command).all(-1) | self.bad_plan
        if self.nonfinite.any():
            command = torch.where(self.nonfinite[:, None], torch.zeros_like(command), command)
        self.offset += 1
        return command
