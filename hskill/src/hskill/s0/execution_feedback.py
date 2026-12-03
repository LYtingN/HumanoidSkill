"""Execution feedback: what the last plans asked of the body, and what the body did.

For each of the last ``segments`` executed plan segments (the ``execute_steps`` control steps between two
decisions) and each of the plan's two feet and two wrists, two displacements of the point relative to the
pelvis, in the pelvis' heading frame at the segment's start:

    asked  = (plan point - plan pelvis, at the frame the body should have reached) - (point - pelvis at the start)
    actual = (point - pelvis at the segment's end)                                  - (point - pelvis at the start)

and one flag per segment (1: the segment was executed in this episode, 0: not yet). A real robot has all of
it from the joint encoders (forward kinematics) and the IMU's heading change over the segment; the robot's
position in the world does not enter. Nothing here names the task.

The values are scaled to units of 5 cm, the size of one segment's wrist motion.
"""
import torch

POINTS = 4       # left foot, right foot, left wrist, right wrist (the plan's points 1..4)
ROW = 2 * 3 * POINTS + 1
SCALE = 20.0     # 1 / (5 cm)
LIMIT = 10.0     # 50 cm: a diverged plan must not put huge values into the actor


def heading(quat):
    """Yaw (rad) of wxyz quaternions [..., 4]."""
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def relative(points, pelvis, yaw):
    """World points [N, P, 3] relative to the pelvis [N, 3], in the frame turned by ``yaw`` [N] about z."""
    d = points - pelvis[:, None]
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    return torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]), -1)


class ExecutionFeedback:
    def __init__(self, worlds, segments, device):
        self.buffer = torch.zeros(worlds, segments, ROW, device=device)
        self.yaw = self.start = self.asked = None

    @property
    def dim(self):
        return self.buffer.shape[1] * ROW

    def reset(self, ids):
        """A new episode in the worlds ``ids``: no segment executed yet."""
        self.buffer[ids] = 0.0

    def begin(self, points, pelvis, pelvis_quat, plan_points, plan_pelvis):
        """At a decision, after the plan is set. ``points`` [N, 4, 3] and ``pelvis`` [N, 3] are measured;
        ``plan_points`` and ``plan_pelvis`` are the plan's frame the body should reach by the next decision."""
        self.yaw = heading(pelvis_quat)
        self.start = relative(points, pelvis, self.yaw)
        self.asked = relative(plan_points, plan_pelvis, self.yaw) - self.start

    def end(self, points, pelvis, completed):
        """After the segment's last control step; ``completed`` [N]: the worlds that executed all of it."""
        actual = relative(points, pelvis, self.yaw) - self.start
        row = SCALE * torch.cat((self.asked.flatten(1), actual.flatten(1)), -1)
        row = torch.nan_to_num(row, nan=0.0, posinf=LIMIT, neginf=-LIMIT).clamp(-LIMIT, LIMIT)
        row = torch.cat((row, torch.ones_like(row[:, :1])), -1).to(self.buffer.dtype)
        shifted = torch.cat((self.buffer[:, 1:], row[:, None]), 1)
        self.buffer = torch.where(completed[:, None, None], shifted, self.buffer)

    def features(self, ids=None):
        """[N, segments * 25], oldest segment first."""
        return (self.buffer if ids is None else self.buffer[ids]).flatten(1)
