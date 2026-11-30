"""Batched 37D Dynamic-FM reference to the official MorphMimic five-point interface."""
import mujoco
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from hskill.embodiment import g1_aloha as C
from hskill.s0.odometry import LegKinematics, _axis_angle, root_height_and_velocity
from hskill.s0.supermimic import rot6d_to_matrix
from humanoid_diffusion.keypoints import KP_BODY_NAMES, _matrix_to_quat


class DynamicReference:
    """Torch FK with the same measured-ground odometry as run_csp_morphmimic."""

    def __init__(self, model, device, dt, prefix="robot/"):
        self.dt = dt
        self.legs = LegKinematics(model, C.BODY_JOINT_NAMES, device, prefix=prefix)
        self.chains = []
        pelvis = model.body(prefix + "pelvis").id
        for name in KP_BODY_NAMES:
            body, chain = model.body(prefix + name).id, []
            while body != pelvis:
                if body == 0:
                    raise ValueError(f"{name} is not a pelvis descendant")
                chain.append(body)
                body = int(model.body_parentid[body])
            links = []
            for body in reversed(chain):
                joint = int(model.body_jntadr[body])
                count = int(model.body_jntnum[body])
                if count > 1 or (count and (model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE
                                            or model.jnt_pos[joint].any())):
                    raise ValueError("FK expects fixed links or hinges at the body origin")
                tensor = lambda value: torch.tensor(value, dtype=torch.float32, device=device)
                links.append((tensor(model.body_pos[body]), matrix_from_quat(tensor(model.body_quat[body])),
                              tensor(model.jnt_axis[joint]) if count else None,
                              C.BODY_JOINT_NAMES.index(model.joint(joint).name.removeprefix(prefix)) if count else None))
            self.chains.append(links)

    def keypoints(self, joints, root_pos, root_rot):
        root_pos = root_pos.expand(*joints.shape[:-1], 3)
        root_rot = root_rot.expand(*joints.shape[:-1], 3, 3)
        positions, rotations = [], []
        for links in self.chains:
            pos, rot = root_pos, root_rot
            for offset, fixed, axis, index in links:
                pos = pos + (rot @ offset[:, None])[..., 0]
                rot = rot @ fixed
                if index is not None:
                    rot = rot @ _axis_angle(axis, joints[..., index])
            positions.append(pos)
            rotations.append(rot)
        return torch.stack(positions, -2), _matrix_to_quat(torch.stack(rotations, -3))

    @torch.no_grad()
    def plan(self, joints, rotation, pelvis_pos, pelvis_quat, measured_joints):
        joints, rotation = joints.float(), rotation.float()
        root = matrix_from_quat(pelvis_quat.float())
        root_rot = root[:, None] @ rot6d_to_matrix(rotation)
        height, velocity = root_height_and_velocity(self.legs, joints, root_rot, measured_joints.float(),
                                                     root, pelvis_pos[:, 2].float(), self.dt)
        root_pos = pelvis_pos.float()[:, None].expand(-1, joints.shape[1], -1).clone()
        root_pos[:, 1:, :2] += (velocity[:, :-1, :2] * self.dt).cumsum(1)
        root_pos[..., 2] = height
        return self.keypoints(joints, root_pos, root_rot)
