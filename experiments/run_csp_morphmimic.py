"""Closed-loop Dynamic-FM CSP -> MorphMimic on the native CPU can scene.

Run with HumanoidSkill/can-pnp/.venv/bin/python HumanoidSkill/experiments/run_csp_morphmimic.py
Add --official-human-five for the official v0.1 g1_amber human/five tracker.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
from scipy.spatial.transform import Rotation
from mjlab.scene import Scene

REPO = Path(__file__).resolve().parents[1]
WORK = REPO.parent
UMI = WORK / "UMI-Diffusion"
RELEASE = REPO / "downloads/morphmimic-v0.1"
sys.path[:0] = [str(UMI / "Dynamic-FM"), str(UMI / "Humanoid-Diffusion"), str(REPO / "hskill/src"),
                str(REPO / "tasks/can_pnp/src"), str(RELEASE / "source")]
from can_pnp.scene.config import CanPnpSceneCfg, HeadCameraCfg, SceneGeometryCfg
from can_pnp.scene.env_cfg import CanPnpEnvCfgArgs, make_scene_cfg
from can_pnp.starts import GRASP_STARTS, MEASURED_GRIPPER
from deploy.sim2sim.obs import GOAL_K
from deploy.sim2sim.policy_node import PolicyRunner
from hskill.embodiment import g1_aloha as G1
from hskill.s0.odometry import LegKinematics, root_height_and_velocity
from hskill.s0.supermimic import rot6d_to_matrix
from humanoid_diffusion.keypoints import KP_BODY_NAMES, KP_NAMES
from humanoid_diffusion.model import load_policy


COMMAND_COLORS = ((255, 216, 60), (43, 222, 210), (192, 112, 255), (60, 160, 255), (255, 102, 63))


def draw_commands(overview, cameras, window):
    """Project world-space targets into the centered perspective overview camera."""
    camera = mujoco.mjv_averageCamera(cameras[0], cameras[1])
    forward = camera.forward / np.linalg.norm(camera.forward)
    right = np.cross(forward, camera.up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    relative = window - camera.pos
    depth = relative @ forward
    focal = overview.height * camera.frustum_near / (camera.frustum_top - camera.frustum_bottom)
    draw = ImageDraw.Draw(overview)
    for i, color in enumerate(COMMAND_COLORS):
        if np.any(depth[:, i] <= camera.frustum_near):
            continue
        x = overview.width / 2 + focal * (relative[:, i] @ right) / depth[:, i]
        y = overview.height / 2 - focal * (relative[:, i] @ up) / depth[:, i]
        points = list(zip(x.tolist(), y.tolist()))
        draw.line(points, fill="black", width=5)
        draw.line(points, fill=color, width=3)
        px, py = points[0]
        draw.ellipse((px-5, py-5, px+5, py+5), fill=color, outline="black", width=1)


class MotionReference:
    """Convert predicted joint/relative-root plans to the release's 10-frame motion goal."""

    def __init__(self, model, qadr, execute_steps):
        self.model = model
        self.fk = mujoco.MjData(model)
        self.qadr = qadr
        self.execute_steps = execute_steps
        self.legs = LegKinematics(model, G1.BODY_JOINT_NAMES, "cpu", prefix="robot/")

    def update(self, plan, data, robot, tick):
        q = plan["body_action_pred"][0]
        dt = robot.control_dt
        pelvis = data.body("robot/pelvis")
        root = torch.from_numpy(pelvis.xmat.reshape(3, 3).copy()).float()[None]
        root_rot = root[:, None] @ rot6d_to_matrix(plan["root_rotation_pred"])
        height, velocity = root_height_and_velocity(
            self.legs, q[None], root_rot, torch.from_numpy(data.qpos[self.qadr]).float()[None],
            root, torch.tensor([pelvis.xpos[2]], dtype=torch.float32), dt)
        xyz = np.broadcast_to(pelvis.xpos, (len(q), 3)).copy()
        xyz[1:, :2] += (velocity[0, :-1, :2].numpy() * dt).cumsum(0)
        xyz[:, 2] = height[0]
        quats = Rotation.from_matrix(root_rot[0].numpy()).as_quat(scalar_first=True)
        self.frames = np.zeros((len(q), 240))
        self.frames[:, :29] = robot.to_canonical(q.numpy())
        self.frames[:, 29:58] = np.gradient(self.frames[:, :29], dt, axis=0)
        bodies = [self.model.body("robot/" + n).id for n in robot.tracked_bodies]
        # The motion encoder consumes canonical q/dq and torso pose from these FK states.
        self.fk.qpos[:] = data.qpos
        root_adr = self.model.joint("robot/floating_base_joint").qposadr[0]
        for i in range(len(q)):
            self.fk.qpos[root_adr:root_adr + 7] = np.r_[xyz[i], quats[i]]
            self.fk.qpos[self.qadr] = q[i].numpy()
            mujoco.mj_kinematics(self.model, self.fk)
            self.frames[i, 58:100] = self.fk.xpos[bodies].ravel()
            self.frames[i, 100:156] = self.fk.xquat[bodies].ravel()
        self.start = tick

    def window(self, step_id, imu_quat, q):
        start = step_id - self.start + 1
        if not 1 <= start <= self.execute_steps or start + GOAL_K > len(self.frames):
            raise ValueError("Tracker window outside the current CSP plan")
        return self.frames[start:start + GOAL_K]

    def five_point_plan(self, slots):
        pos = self.frames[:, 58:100].reshape(-1, 14, 3)
        quat = self.frames[:, 100:156].reshape(-1, 14, 4)
        return pos[:, slots], quat[:, slots]


def set_start(m, d, geom, episode, phase, qadr, grip_adr):
    row = json.loads(GRASP_STARTS.read_text())[str(episode)]
    frame = row["phases"][phase]
    measured = json.loads(MEASURED_GRIPPER.read_text())[str(episode)][phase]
    mujoco.mj_resetDataKeyframe(m, d, 0)
    for joint, pos, quat in [("robot/floating_base_joint", frame["root_pos"], frame["root_quat"]),
                             ("can/can_root", frame["can_pos"], frame["can_quat"]),
                             ("shelf_can/can_root", frame["shelf_can_pos"], frame["shelf_can_quat"])]:
        adr = m.joint(joint).qposadr[0]
        d.qpos[adr:adr + 7] = np.r_[pos, quat]
    d.qpos[qadr] = [frame["joint_pos"][j] for j in G1.BODY_JOINT_NAMES]
    d.qpos[grip_adr] = G1.GRIPPER_CLOSED_Q * (1 - np.array(measured) / G1.GRIPPER_OPEN_WIDTH)
    mirrors = [m.joint("robot/" + j).qposadr[0] for j in G1.MIRROR_GRIPPER_JOINT_NAMES]
    d.qpos[mirrors] = d.qpos[grip_adr]
    table = m.body("table/mocap_base").mocapid[0]
    d.mocap_pos[table] = [row["table_front_x"] + geom.table_size[0] / 2, row["table_center_y"], 0]
    d.mocap_pos[m.body("box/mocap_base").mocapid[0]] = [*geom.upper_box_center[:2], 0]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    return frame["frame"]


def proprio(d, qadr, grip_adr):
    pelvis = d.body("robot/pelvis")
    base = Rotation.from_matrix(pelvis.xmat.reshape(3, 3))
    parts = [d.qpos[qadr]]
    for side in ("left", "right"):
        wrist = d.body(f"robot/{side}_wrist_yaw_link")
        quat = (base.inv() * Rotation.from_matrix(wrist.xmat.reshape(3, 3))).as_quat(canonical=True, scalar_first=True)
        parts.extend([base.inv().apply(wrist.xpos - pelvis.xpos), quat])
    widths = G1.GRIPPER_OPEN_WIDTH * (1 - d.qpos[grip_adr] / G1.GRIPPER_CLOSED_Q)
    return torch.from_numpy(np.concatenate([*parts, base.inv().apply([0, 0, -1]), widths]).astype(np.float32))


def export_mjlab_replay(path, model, data, poses, fps, command_windows):
    """Save an orbitable mjlab/Viser replay with the rollout's actual robot and object poses."""
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene

    server = viser.ViserServer(host="127.0.0.1", port=0, verbose=False)
    try:
        scene = MjlabViserScene(server, model, num_envs=1)
        scene.camera_tracking_enabled = False
        data.qpos[:] = poses[0]
        mujoco.mj_forward(model, data)
        center = (data.body("robot/pelvis").xpos + data.body("can/can").xpos) / 2
        server.initial_camera.look_at = center
        server.initial_camera.position = center + np.array([-.85, -2.2, .85])
        server.initial_camera.up = (0., 0., 1.)
        scene.update_from_mjdata(data)
        markers = []
        if command_windows:
            for i, (name, color) in enumerate(zip(KP_NAMES, COMMAND_COLORS)):
                points = command_windows[0][:, i]
                head = server.scene.add_icosphere(f"/commands/{name}/target", radius=.033,
                                                  color=color, subdivisions=2, position=points[0])
                trail = server.scene.add_line_segments(f"/commands/{name}/window",
                                                       np.stack((points[:-1], points[1:]), axis=1),
                                                       color, thickness=.013)
                markers.append((head, trail))
        recording = server.get_scene_serializer()
        for frame_id, pose in enumerate(poses):
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            scene.update_from_mjdata(data)
            for i, (head, trail) in enumerate(markers):
                points = command_windows[frame_id][:, i]
                head.position = points[0]
                trail.points = np.stack((points[:-1], points[1:]), axis=1)
            recording.insert_sleep(1 / fps)
        html = recording.as_html()
        if markers:
            labels = "　".join(f'<span style="color:rgb{color}">●</span> {name}'
                               for color, name in zip(COMMAND_COLORS, ("骨盆", "左踝", "右踝", "左腕", "右腕")))
            legend = ('<aside style="position:fixed;top:12px;left:50%;transform:translateX(-50%);'
                      'z-index:1000;background:#171923e8;color:white;padding:7px 12px;border-radius:6px;'
                      'font:14px sans-serif;pointer-events:none;text-align:center">'
                      f'{labels}<br>球为下一步位置命令，线为未来 0.20 秒的命令窗口</aside>')
            html = html.replace("</body>", legend + "</body>")
        path.write_text(html)
    finally:
        server.stop()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    fm, config = load_policy(args.csp, device="cpu")
    ds = config["dataset"]
    if (not fm.context_smoothing or tuple(ds["feature_names"]["observation.state"]) != G1.BODY_JOINT_NAMES
            or (fm.obs_horizon, fm.action_dim, fm.execute_steps, fm.horizon) != (2, 37, 8, 32)):
        raise ValueError("Expected the 32-frame G1 CSP checkpoint")
    geom = SceneGeometryCfg(can_mass=.1)
    scene = CanPnpSceneCfg(geometry=geom, camera=HeadCameraCfg(width=320, height=240))
    m = Scene(make_scene_cfg(CanPnpEnvCfgArgs(num_envs=1, randomize=False, scene=scene)), "cpu").compile()
    d = mujoco.MjData(m)
    joint_ids = [m.joint("robot/" + n).id for n in G1.BODY_JOINT_NAMES]
    qadr, vadr = m.jnt_qposadr[joint_ids], m.jnt_dofadr[joint_ids]
    grip_adr = [m.joint("robot/" + n).qposadr[0] for n in G1.GRIPPER_JOINT_NAMES]
    actuators = [m.actuator("robot/" + n).id for n in G1.BODY_JOINT_NAMES]
    fingers = [m.actuator("robot/" + n).id for n in G1.GRIPPER_JOINT_NAMES]
    ref = MotionReference(m, qadr, fm.execute_steps)
    if args.official_human_five:
        from hskill.s0.official_five import HumanFiveReference
        tracked = json.loads((args.tracker / "g1_amber.json").read_text())["robot"]["tracked_bodies"]
        slots = [tracked.index(name) for name in KP_BODY_NAMES]
        human_ref = HumanFiveReference(RELEASE / "source/deploy/vr_teleop/gmr_configs/stand.json",
                                       tracked, fm.execute_steps, horizon=fm.horizon, window="official")
        policy = PolicyRunner(args.tracker, args.robot, human_ref, interface="human", human_points="five")
    else:
        policy = PolicyRunner(args.tracker, args.robot, ref, interface="motion")
    robot = policy.robot
    if tuple(robot.native_joint_names) != G1.BODY_JOINT_NAMES or not np.isclose(robot.control_dt, .02):
        raise ValueError("Incompatible tracker joint layout or timing")
    m.opt.timestep = robot.physics_dt
    m.actuator_gainprm[actuators, 0] = robot.kp
    m.actuator_biasprm[actuators, 1] = -robot.kp
    m.actuator_biasprm[actuators, 2] = -robot.kd
    m.actuator_forcerange[actuators] = np.stack([-robot.effort_limit, robot.effort_limit], axis=1)
    frame = set_start(m, d, geom, args.episode, args.phase, qadr, grip_adr)
    imu = m.body("robot/" + robot.imu_body).id
    can = m.body("can/can").id
    pads = {m.body("robot/" + n).id for n in G1.RIGHT_FINGER_BODIES}
    initial_z = d.xpos[can, 2]
    max_z = initial_z
    contacts = 0
    errors = []
    replay_poses = []
    command_windows = []
    rng = torch.Generator().manual_seed(args.seed)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 102, -16, 2.65
    steps = round(args.seconds / robot.control_dt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        ego = stack.enter_context(mujoco.Renderer(m, height=240, width=320))
        view = stack.enter_context(mujoco.Renderer(m, height=360, width=480))
        writer = imageio_ffmpeg.write_frames(str(args.output), (800, 360), fps=25, codec="libx264",
                                             macro_block_size=1, output_params=["-movflags", "+faststart"])
        writer.send(None)
        stack.callback(writer.close)
        for tick in range(steps):
            offset = tick % fm.execute_steps
            if offset in (0, fm.execute_steps - 1) or tick % 2 == 0:
                ego.update_scene(d, camera="head_camera")
                rgb = ego.render()
            if offset in (0, fm.execute_steps - 1):
                img = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()
                img = torch.nn.functional.interpolate(img, size=(ds["image_size"],)*2, mode="area")[0].round().byte()
                state = proprio(d, qadr, grip_adr)
                if offset == 0:
                    images = torch.stack([prev_img if tick else img, img])[None]
                    states = torch.stack([prev_state if tick else state, state])[None]
                    plan = fm.predict_action(images, states, generator=rng)
                    ref.update(plan, d, robot, tick)
                    if args.official_human_five:
                        human_ref.update(*ref.five_point_plan(slots))
                prev_img, prev_state = img, state
            spatial = np.empty(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, imu, spatial, 1)
            target = policy.step(tick, d.xquat[imu].copy(), spatial[:3], d.qpos[qadr], d.qvel[vadr])
            d.ctrl[actuators] = target
            widths = plan["gripper_width_pred"][0, offset].numpy().clip(0, G1.GRIPPER_OPEN_WIDTH)
            d.ctrl[fingers] = G1.GRIPPER_CLOSED_Q * (1 - widths / G1.GRIPPER_OPEN_WIDTH)
            if not np.isfinite(d.ctrl).all():
                raise FloatingPointError("Non-finite tracker action")
            mujoco.mj_step(m, d, nstep=robot.decimation)
            mujoco.mj_forward(m, d)
            if not np.isfinite(d.qpos).all():
                raise FloatingPointError("Non-finite simulation state")
            errors.append(np.abs(d.qpos[qadr] - plan["body_action_pred"][0, offset + 1].numpy()).mean())
            max_z = max(max_z, d.xpos[can, 2])
            touched = set()
            for contact in d.contact:
                a, b = m.geom_bodyid[contact.geom]
                if can in (a,b):
                    touched.add(b if a == can else a)
            contacts += int(pads <= touched)
            fell = d.body("robot/pelvis").xpos[2] < .55
            if tick % 2 == 0:
                if args.mjlab_html:
                    replay_poses.append(d.qpos.copy())
                camera.lookat[:] = (d.body("robot/pelvis").xpos + d.xpos[can]) / 2
                camera.lookat[2] = .83
                view.update_scene(d, camera=camera)
                overview = Image.fromarray(view.render())
                if args.show_commands:
                    window = policy.last_ref.reshape(GOAL_K, 24, 7)[:, human_ref.slots, :3]
                    draw_commands(overview, view.scene.camera, window)
                    if args.mjlab_html:
                        command_windows.append(window.astype(np.float32))
                panel = Image.new("RGB", (800, 360))
                panel.paste(overview, (0,0))
                panel.paste(Image.fromarray(rgb), (480,60))
                draw = ImageDraw.Draw(panel)
                label = "g1_amber human/five" if args.official_human_five else f"{args.robot} motion"
                draw.text((490,22), f"CSP  |  {label}  |  head RGB", fill="white")
                draw.text((490,315), f"ep {args.episode}   {args.phase}   {d.time:.2f} s", fill="white")
                if args.show_commands:
                    for i, name in enumerate(("Pelvis", "L ankle", "R ankle", "L wrist", "R wrist")):
                        draw.text((490 + i*61, 42), name, fill=COMMAND_COLORS[i])
                    draw.text((490,338), "Dot: next target    Line: 10-step window", fill="white")
                writer.send(np.asarray(panel))
            if fell:
                break
    box = d.mocap_pos[m.body("box/mocap_base").mocapid[0]]
    inside_xy = np.all(np.abs(d.xpos[can,:2]-box[:2]) < np.asarray(geom.upper_box_size[:2])/2-geom.box_wall_thickness)
    result = dict(csp=str(args.csp), tracker=str(args.tracker), robot=args.robot,
                  interface=f"action_{policy.interface}", episode=args.episode,
                  phase=args.phase, start_frame=frame, seed=args.seed, steps=tick+1, seconds=d.time, fell=bool(fell),
                  joint_tracking_mae_deg=float(np.rad2deg(np.mean(errors))),
                  max_can_rise_m=float(max_z-initial_z), both_fingers_contact_steps=contacts,
                  ended_in_box=bool(inside_xy and geom.box_bottom_z < d.xpos[can,2] < geom.box_bottom_z+geom.can_height))
    if args.official_human_five:
        result.update(human_points="five", tracker_window="official", keypoint_bodies=list(KP_BODY_NAMES))
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)
    if args.mjlab_html:
        export_mjlab_replay(args.output.with_suffix(".html"), m, d, replay_poses, 25, command_windows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csp", type=Path, default=WORK/"model/can_pnp_dynamic_fm_csp_epoch018_step62316_ema.pt")
    p.add_argument("--tracker", type=Path)
    p.add_argument("--robot")
    p.add_argument("--official-human-five", action="store_true",
                   help="Use the v0.1 g1_amber action_human head with the five-point fine-tuning adapter")
    p.add_argument("--episode", type=int, default=3)
    p.add_argument("--phase", choices=("APPROACH","REACH","CLOSE"), default="APPROACH")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seconds", type=float, default=20.)
    p.add_argument("--mjlab-html", action="store_true", help="Export an interactive mjlab 3D replay beside the MP4")
    p.add_argument("--show-commands", action="store_true", help="Draw the official human/five position command window")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.show_commands and not args.official_human_five:
        p.error("--show-commands requires --official-human-five")
    if args.official_human_five:
        if args.tracker is not None or args.robot is not None:
            p.error("--official-human-five selects its own tracker and robot")
        args.tracker, args.robot = RELEASE/"morphmimic_policy", "g1_amber"
    else:
        args.tracker = args.tracker or WORK/"model/g1_five_60000_onnx"
        args.robot = args.robot or "g1"
    if args.output is None:
        variant = "_official_human_five" if args.official_human_five else ""
        overlay = "_commands" if args.show_commands else ""
        args.output = WORK / f"model/demo/csp_morphmimic{variant}_ep{args.episode}{overlay}.mp4"
    if not np.isfinite(args.seconds) or round(args.seconds * 50) < 1:
        p.error("--seconds must include at least one control step")
    run(args)
