"""Validate the Dynamic-FM adapter against MuJoCo FK, including translated/tilted roots."""
import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from hskill.embodiment import g1_aloha as C
from hskill.s0.dynamic_reference import DynamicReference
from hskill.s0.supermimic import matrix_to_rot6d
from humanoid_diffusion.keypoints import KP_BODY_NAMES


def test_dynamic_reference_matches_mujoco():
    torch.manual_seed(4)
    model = mujoco.MjModel.from_xml_path(str(C.ROBOT_XML))
    fk = DynamicReference(model, "cpu", .02, prefix="")
    joints = torch.tensor(C.DEPLOY_DEFAULT_ANGLES).repeat(2, 5, 1) + .15 * torch.randn(2, 5, 29)
    root_pos = torch.randn(2, 5, 3)
    root_rot = matrix_from_quat(torch.nn.functional.normalize(torch.randn(2, 5, 4), dim=-1))
    pos, quat = fk.keypoints(joints, root_pos, root_rot)
    got_rot = matrix_from_quat(quat)
    data = mujoco.MjData(model)
    qadr = [model.joint(j).qposadr[0] for j in C.BODY_JOINT_NAMES]
    bodies = [model.body(b).id for b in KP_BODY_NAMES]
    for b in range(2):
        for t in range(5):
            data.qpos[:] = model.qpos0
            data.qpos[:3] = root_pos[b, t].numpy()
            mujoco.mju_mat2Quat(data.qpos[3:7], root_rot[b, t].double().numpy().ravel())
            data.qpos[qadr] = joints[b, t].numpy()
            mujoco.mj_kinematics(model, data)
            np.testing.assert_allclose(pos[b, t], data.xpos[bodies], atol=5e-7)
            np.testing.assert_allclose(got_rot[b, t], data.xmat[bodies].reshape(5, 3, 3), atol=1e-6)


def test_constant_reference_preserves_measured_root_and_keypoints():
    model = mujoco.MjModel.from_xml_path(str(C.ROBOT_XML))
    fk = DynamicReference(model, "cpu", .02, prefix="")
    measured = torch.tensor(C.DEPLOY_DEFAULT_ANGLES).repeat(2, 1)
    joints = measured[:, None].expand(-1, 32, -1)
    quat = torch.nn.functional.normalize(torch.tensor([[1., .1, .2, .3], [1., -.2, 0., .3]]), dim=-1)
    pos = torch.tensor([[2., -3., .8], [-1., 4., .7]])
    relative = matrix_to_rot6d(torch.eye(3)).expand(2, 32, -1)
    targets, orientations = fk.plan(joints, relative, pos, quat, measured)
    torch.testing.assert_close(targets[:, :, 0], pos[:, None].expand(-1, 32, -1), atol=1e-6, rtol=0)
    torch.testing.assert_close(orientations[:, :, 0], quat[:, None].expand(-1, 32, -1), atol=1e-6, rtol=0)
    expected, expected_q = fk.keypoints(joints, pos[:, None], matrix_from_quat(quat)[:, None])
    torch.testing.assert_close(targets, expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(orientations, expected_q, atol=1e-6, rtol=0)
