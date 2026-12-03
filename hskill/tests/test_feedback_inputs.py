"""Execution feedback features and growing a FlashSAC checkpoint's inputs (CPU)."""
import copy
import math

import torch

from hskill.learners.flashsac.learner import FlashSAC
from hskill.s0.execution_feedback import ROW, SCALE, ExecutionFeedback


def quat_z(yaw):
    return torch.stack((torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)), -1)


def test_feedback_is_heading_and_position_invariant():
    torch.manual_seed(0)
    n = 5
    pelvis, points = torch.randn(n, 3), torch.randn(n, 4, 3)
    plan_pelvis, plan_points = pelvis + 0.02, points + torch.randn(n, 4, 3) * 0.05
    end_pelvis, end_points = pelvis + 0.01, points + torch.randn(n, 4, 3) * 0.03
    done = torch.ones(n, dtype=torch.bool)

    def run(yaw, shift):
        c, s = math.cos(yaw), math.sin(yaw)
        turn = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        move = lambda x: x @ turn.T + shift  # noqa: E731
        fb = ExecutionFeedback(n, 2, "cpu")
        fb.begin(move(points), move(pelvis), quat_z(torch.full((n,), yaw)), move(plan_points), move(plan_pelvis))
        fb.end(move(end_points), move(end_pelvis), done)
        return fb.features()

    a, b = run(0.0, torch.zeros(3)), run(1.3, torch.tensor([4.0, -2.0, 0.0]))
    assert a.shape == (n, 2 * ROW)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.all(a[:, :ROW] == 0)  # the older segment: none yet
    row = a[:, ROW:]
    asked = (plan_points - plan_pelvis[:, None]) - (points - pelvis[:, None])
    actual = (end_points - end_pelvis[:, None]) - (points - pelvis[:, None])
    assert torch.allclose(row[:, :12], SCALE * asked.flatten(1), atol=1e-5)
    assert torch.allclose(row[:, 12:24], SCALE * actual.flatten(1), atol=1e-5)
    assert torch.all(row[:, 24] == 1)


def test_feedback_keeps_unfinished_worlds_and_resets():
    fb = ExecutionFeedback(3, 2, "cpu")
    z, q = torch.zeros(3, 3), quat_z(torch.zeros(3))
    pts = torch.zeros(3, 4, 3)
    fb.begin(pts, z, q, pts + 0.05, z)
    fb.end(pts + 0.02, z, torch.tensor([True, False, True]))
    f = fb.features()
    assert f[1].abs().sum() == 0 and f[0, -1] == 1
    assert torch.allclose(f[0, ROW:ROW + 3], torch.full((3,), 1.0)) and torch.allclose(f[0, ROW + 12:ROW + 15], torch.full((3,), 0.4))
    fb.reset(torch.tensor([0]))
    assert fb.features()[0].abs().sum() == 0 and fb.features()[2, -1] == 1
    plan = pts.clone()
    plan[0] = float("nan")
    fb.begin(pts, z, q, plan, z)
    fb.end(pts, z, torch.ones(3, dtype=torch.bool))
    assert torch.isfinite(fb.features()).all()


def test_grown_checkpoint_computes_the_same():
    torch.manual_seed(0)
    obs, state, action, extra_obs, extra_state = 24, 9, 5, 7, 3
    small = FlashSAC(obs, state, action, "cpu", noise_scale=2.5)
    batch = dict(actor_observation=torch.randn(64, obs), actor_next_observation=torch.randn(64, obs),
                 observation=torch.randn(64, state), next_observation=torch.randn(64, state),
                 action=torch.rand(64, action) * 2 - 1, reward=torch.randn(64), terminated=torch.zeros(64))
    small.calibrate(batch)
    for _ in range(4):
        small.update(copy.deepcopy(batch))
    ckpt = copy.deepcopy(small.checkpoint())
    big = FlashSAC(obs + extra_obs, state + extra_state, action, "cpu", noise_scale=2.5)
    big.load_checkpoint(ckpt)
    o, s, a = torch.randn(16, obs), torch.randn(16, state), torch.rand(16, action) * 2 - 1
    more_o, more_s = torch.cat((o, 3 * torch.randn(16, extra_obs)), -1), torch.cat((s, 3 * torch.randn(16, extra_state)), -1)
    with torch.no_grad():
        mean, std = small.actor.network.get_mean_and_std(o, training=False)
        mean2, std2 = big.actor.network.get_mean_and_std(more_o, training=False)
        q, _ = small.critic.network(s, a, training=False)
        q2, _ = big.critic.network(more_s, a, training=False)
        t, _ = small.target.network(s, a, training=False)
        t2, _ = big.target.network(more_s, a, training=False)
    assert torch.allclose(mean, mean2, atol=1e-5) and torch.allclose(std, std2, atol=1e-5)
    assert torch.allclose(q, q2, atol=1e-5) and torch.allclose(t, t2, atol=1e-5)
    # The grown learner trains, and its new inputs come to matter.
    wide = dict(batch, actor_observation=torch.cat((batch["actor_observation"], torch.randn(64, extra_obs)), -1),
                actor_next_observation=torch.cat((batch["actor_next_observation"], torch.randn(64, extra_obs)), -1),
                observation=torch.cat((batch["observation"], torch.randn(64, extra_state)), -1),
                next_observation=torch.cat((batch["next_observation"], torch.randn(64, extra_state)), -1))
    for _ in range(4):
        info = big.update(copy.deepcopy(wide))
    assert all(math.isfinite(v) for v in info.values())
    assert big.actor.network.embedder.w.w.weight[:, obs:].abs().sum() > 0
    assert big.critic.network.embedder.w.weight[..., state:state + extra_state].abs().sum() > 0
    # A checkpoint of the grown learner resumes without growing.
    again = FlashSAC(obs + extra_obs, state + extra_state, action, "cpu", noise_scale=2.5)
    again.load_checkpoint(copy.deepcopy(big.checkpoint()))
