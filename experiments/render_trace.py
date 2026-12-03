"""render_trace.py DIR [DIR ...]: MP4s of the episodes eval_overcommand.py --video-trace stored in DIR
(``*.npz`` beside ``model.mjb``), drawn as experiments.eval_overcommand.WorldVideo draws them: the plan's
remaining frames as coloured paths, the right-wrist point asked for at this step as a red ball, a caption.
Needs an offscreen renderer (MUJOCO_GL=egl). An episode whose MP4 exists is skipped."""
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

COLORS = ((1., .82, .05, 1.), (.05, .95, .9, 1.), (1., .28, .82, 1.), (.16, .53, 1., 1.), (1., .22, .12, 1.))
SIZE = (960, 640)


def geom(scene, kind, size, pos, color):
    if scene.ngeom >= scene.maxgeom:
        return None
    g = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float), np.eye(3).flatten(), np.asarray(color, np.float32))
    return g


for directory in map(Path, sys.argv[1:]):
    traces = sorted(directory.glob("*.npz"))
    if not traces:
        continue
    model = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
    data = mujoco.MjData(model)
    glob = model.vis.global_
    glob.offwidth, glob.offheight = max(glob.offwidth, SIZE[0]), max(glob.offheight, SIZE[1])
    renderer = mujoco.Renderer(model, height=SIZE[1], width=SIZE[0])
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 45.0, -35.0, 2.6
    pelvis = next(b for b in range(model.nbody) if model.body(b).name.endswith("pelvis"))
    for trace in traces:
        out = trace.with_suffix(".mp4")
        if out.exists():
            continue
        z = np.load(trace, allow_pickle=True)
        model.geom_rgba[:] = z["geom_rgba"]
        writer = imageio_ffmpeg.write_frames(str(out), SIZE, fps=int(z["fps"]), codec="libx264", output_params=["-movflags", "+faststart"])
        writer.send(None)
        for i in range(len(z["qpos"])):
            data.qpos[:], data.mocap_pos[:], data.mocap_quat[:] = z["qpos"][i], z["mocap_pos"][i], z["mocap_quat"][i]
            mujoco.mj_forward(model, data)
            camera.lookat[:] = data.xpos[pelvis]
            renderer.update_scene(data, camera=camera)
            scene, plan, k = renderer.scene, z["plan"][i], int(z["k"][i])
            plan = plan[np.isfinite(plan).all((1, 2))]
            if len(plan) > 1:
                for path, color in zip(plan[k:].transpose(1, 0, 2), COLORS):
                    for a, b in zip(path[:-1], path[1:]):
                        if np.linalg.norm(b - a) > 1e-5 and (g := geom(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, (0, 0, 0), (0, 0, 0), color)):
                            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, .012, np.asarray(a, float), np.asarray(b, float))
                geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, (.035, 0, 0), plan[min(k + 1, len(plan) - 1), 4], (1., .1, .1, .85))
            canvas = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((0, 0, SIZE[0], 30), fill=(0, 0, 0))
            draw.text((10, 8), f"{z['label']}   {z['caption'][i]}", fill=(255, 255, 255))
            writer.send(np.ascontiguousarray(np.asarray(canvas)))
        writer.close()
        print(out)
    renderer.close()
