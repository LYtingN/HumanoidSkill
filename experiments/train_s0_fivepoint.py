"""Fine-tune the five-point tracker (S0) with PPO inside the can-pnp loop, under a frozen S1.

The scene, the FM, the noise actor and the episode logic are those of experiments/train_fivepoint.py
(``FivePointTask``): S1 replans every eight control steps and stays frozen. What is trained here is the
v0.1 human/five tracker itself, the weights of its ONNX graph, on the commands S1 actually sends.

Each control step is one PPO step. The tracker's action is its graph output plus Gaussian noise; the
executed (noisy) action is what the tracker observes as its last action. The reward per control step is

    track_weight x (1 - e / track_sigma)       e: mean distance (m) of the two measured wrists from the
                                                  plan frame of the same step (linear, at least -3; with
                                                  --track-kind kernel: exp(-(e / track_sigma)^2))
  - fail_penalty                                on an environment termination (fall, dropped can)

and, separately, the decision's task reward (placement and shaping, as S1 receives it) on the last control
step of each decision. The two streams have their own value heads and discounts: an action moves the
tracking error within a fraction of a second, a placement pays seconds later. Their advantages are each
scaled to unit deviation and added with ``--task-weight``.

``--intent demo`` replaces S1 by the demonstrations' own motion: every decision's plan is the recorded
five points of the episode's next frames (and its gripper commands), from starts every 0.5 s of every
training episode, so the tracker practises the motion it is meant to realize instead of a noise actor's
steered commands. The error ``e`` is then usually widened with ``--pelvis-weight``, ``--ankle-weight`` and
``--wrist-rot-scale``: the weighted mean distance of the five measured points from the plan frame, plus
the scale (m / rad) times the mean angle between the measured and planned wrist orientations.

With ``--task-weight 0`` the tracker only learns to realize what it is asked (S0 with its own signal).
With a positive weight it also learns which errors cost the task. ``--anchor-*`` keep chosen joint groups
near the released policy's action on the same inputs, so the gait is not unlearned for lack of a
locomotion reward. ``--prior-fraction`` of the worlds run the FM prior (unsteered plans) instead of the
noise actor, and ``--can-extra-mass`` randomizes the carried load.

    python -m experiments.train_s0_fivepoint --s1 <flashsac.pt> --out-dir logs/s0/run

Writes ``s0.pt`` ({"tracker": weights by graph name, ...}); pass it as ``--tracker-weights`` to
experiments/train_fivepoint.py and experiments/eval_overcommand.py.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

from experiments.train_fivepoint import PHASES, FivePointTask, atomic_save

LEGS, WAIST, ARMS = slice(0, 12), slice(12, 15), slice(15, 29)  # the tracker's canonical joint order
PARTS = {"encoder": ("policy.human_encoder.",), "decoder": ("policy.decoder.",),
         "all": ("policy.human_encoder.", "policy.decoder.")}


class Critic(nn.Module):
    def __init__(self, dim, hidden=(512, 512, 256)):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        layers, last = [], dim
        for width in hidden:
            layers += [nn.Linear(last, width), nn.ELU()]
            last = width
        self.net = nn.Sequential(*layers, nn.Linear(last, 2))  # tracking value, task value

    def calibrate(self, x):
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0).clamp_min(1e-3))

    def forward(self, x):
        return self.net(((x - self.mean) / self.std).clamp(-10, 10))


def train(args):
    from can_pnp.scene.config import CanPnpSceneCfg, HeadCameraCfg, SceneGeometryCfg
    from can_pnp.scene.env_cfg import CanPnpEnvCfgArgs, make_env
    from can_pnp.task_spec import TaskCfg

    for source in (args.fm.parent / "inference_source", args.tracker_release / "source"):
        if source.is_dir():
            sys.path.insert(0, str(source.resolve()))
    from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
    from hskill.learners.flashsac.network import FlashSACActor
    from hskill.s0.official_five_batch import BatchedOfficialFive
    from hskill.s0.onnx_torch import LoraOnnx, TrainableOnnx

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    shared = ("tracker_window", "gripper_hysteresis", "measured_gripper", "reach_weight", "dense_starts",
              "upright_release", "throw_speed", "noise_scale", "noise_repeat")
    actors, s1 = [], None
    for path in args.s1:
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if weights["algorithm"] != "flashsac" or weights.get("csp_control"):
            raise ValueError("Expected five-point FlashSAC noise actors without CSP control")
        cfg = weights["config"]
        if s1 is not None and (any(weights.get(k) != s1.get(k) for k in (*shared, "feedback_segments"))
                               or any(cfg[k] != s1["config"][k] for k in ("obs_dim", "action_dim"))):
            raise ValueError(f"{path} was trained with other task settings than {args.s1[0]}")
        s1 = s1 or weights
        actor = FlashSACActor(cfg["blocks"], cfg["obs_dim"], cfg["actor_width"], cfg["action_dim"], cfg.get("prior_std"))
        actor.load_state_dict(weights["actor"])
        actors.append(actor.to(device).eval().requires_grad_(False))
    cfg = s1["config"]
    window = s1.get("tracker_window", "spread")

    geometry = SceneGeometryCfg(can_mass=.1)
    env = make_env(CanPnpEnvCfgArgs(num_envs=args.num_envs, randomize=False, seed=args.seed, enable_time_out=False,
                                    nan_termination=True,
                                    scene=CanPnpSceneCfg(geometry=geometry, camera=HeadCameraCfg(width=320, height=240))),
                   device=str(device))
    try:
        from mujoco_warp._src.types import OverflowType

        motor = None
        if args.motor_strength:
            # Per-world actuator fields replace model arrays: make them before anything reads the model.
            from hskill.embodiment.g1_aloha import BODY_JOINT_NAMES
            from hskill.embodiment.motor_strength import MotorStrength

            motor = MotorStrength(env, BODY_JOINT_NAMES)
        env.sim.wp_model.opt.warn_overflow = int(env.sim.wp_model.opt.warn_overflow) & ~int(OverflowType.LS_ITERATIONS)
        env.sim.create_graph()
        ctrl = BatchedOfficialFive(env, args.fm, release=args.tracker_release, fm_batch=args.fm_batch,
                                   gripper_hysteresis=tuple(s1["gripper_hysteresis"]) if s1["gripper_hysteresis"] else None,
                                   tracker_window=window, tracker_weights=args.init_tracker_weights,
                                   # The plans the noise actors were trained to send: continued chunks, a carried lead.
                                   continue_frames=s1.get("continue_frames") or 0, carry_lead=s1.get("carry_lead") or 0.0,
                                   command_drift=args.command_drift)
        fm = ctrl.fm.eval().requires_grad_(False)
        task = FivePointTask(env, ctrl, geometry, args.episode_seconds, 1.0, args.seed, args.seed,
                             phases=PHASES, measured_gripper=s1["measured_gripper"], reach_weight=s1["reach_weight"],
                             dense_starts=s1["dense_starts"] or args.intent == "demo",
                             task_cfg=TaskCfg(upright_release=s1["upright_release"], throw_speed=s1["throw_speed"]),
                             noise_scale=s1["noise_scale"], noise_repeat=s1["noise_repeat"],
                             can_extra_mass=args.can_extra_mass, motor=motor, motor_strength=args.motor_strength,
                             # The noise actors read the execution feedback they were trained with.
                             feedback_segments=s1.get("feedback_segments") or 0, action_delay_max=args.action_delay_max)
        n, steps_e, tracker = task.n, fm.execute_steps, ctrl.tracker
        graph = tracker.graph
        released = {name: value.clone() for name, value in graph.constants.items() if name.startswith("policy.")}
        if args.lora_rank:
            policy = LoraOnnx(graph, PARTS[args.train_parts], args.lora_rank)
            print(f"Adapters of rank {args.lora_rank} on {len(policy.names)} matrices: "
                  f"{sum(p.numel() for p in policy.parameters())} parameters, the released weights stay fixed", flush=True)
        else:
            policy = TrainableOnnx(graph, PARTS[args.train_parts])
        log_std = nn.Parameter(torch.full((29,), math.log(args.action_std), device=device))
        constants = dict(tracker.constants)
        point_mask = torch.as_tensor(tracker.mask, device=device)
        anchor = torch.zeros(29, device=device)
        anchor[LEGS], anchor[WAIST], anchor[ARMS] = args.anchor_legs, args.anchor_waist, args.anchor_arms
        prior_worlds = torch.arange(n, device=device) < round(args.prior_fraction * n)
        # The other worlds are shared out among the noise actors (world index modulo their number).
        owner = torch.where(prior_worlds, -1, torch.arange(n, device=device) % len(actors))
        scale = s1["noise_scale"]

        def feeds_of(history, goal, heading):
            b = len(history)
            return {"obs_history": history, "goal_human": goal, "human_heading": heading,
                    "human_point_mask": point_mask.expand(b, -1), "human_frame_mask": torch.ones(b, 10, dtype=torch.bool, device=device),
                    "human_heading_mask": torch.ones(b, dtype=torch.bool, device=device), **constants}

        def critic_features():
            """Privileged: the task state, where the plan's wrists are relative to the measured ones (heading
            frame) one, four and eight frames ahead, the execution step and the extra load."""
            data = ctrl.robot.data
            heading = yaw_quat(data.body_link_quat_w[:, ctrl.pelvis])
            wrists = data.body_link_pos_w[:, task.wrists]
            k = ctrl.offset
            ahead = torch.stack([ctrl.plan_pos[:, min(k + d, fm.horizon - 1), 3:5] - wrists for d in (1, 4, 8)], 1)
            ahead = quat_apply_inverse(heading[:, None, None].expand(-1, 3, 2, -1), ahead).flatten(1)
            return torch.cat((task.state(), torch.nan_to_num(ahead).clamp(-2, 2),
                              torch.full((n, 1), k / steps_e, device=device), task.extra_mass[:, None],
                              task.motor_scale[:, None] - 1,
                              *((task.delay[:, None].float(),) if args.action_delay_max else ())), -1)

        from humanoid_diffusion.keypoints import KP_BODY_NAMES

        points = [ctrl.robot.body_names.index(name) for name in KP_BODY_NAMES]
        weight = torch.tensor([args.pelvis_weight, args.ankle_weight, args.ankle_weight, args.wrist_weight,
                               args.wrist_weight], device=device)
        parts = {}

        def command_error(k):
            """Weighted distance (m) of the measured five points from the plan frame of this step, plus the
            wrist orientation error."""
            data, frame = ctrl.robot.data, min(k + 1, fm.horizon - 1)
            distance = (ctrl.plan_pos[:, frame] - data.body_link_pos_w[:, points]).norm(dim=-1)
            dot = (ctrl.plan_quat[:, frame, 3:5] * data.body_link_quat_w[:, points[3:]]).sum(-1).abs()
            angle = 2 * torch.acos(dot.clamp(max=1.0)).mean(-1)
            parts["wrist"], parts["rot"] = distance[:, 3:].mean(-1), angle
            return (distance * weight).sum(-1) / weight.sum() + args.wrist_rot_scale * angle

        task.error_fn = command_error
        if args.intent == "demo":
            from experiments.eval_overcommand import DemoPlans

            demo = DemoPlans(args.demo_root, sorted(set(task.starts.episode_ids)), fm.horizon, device)

            def recorded_plan():
                rows = task.row
                ctrl.set_plan(demo.prediction([task.starts.episode_ids[r] for r in rows.tolist()],
                                              (task.starts.frame[rows] + task.steps.cpu()).tolist()))

            task.plan_fn = recorded_plan
            print(f"Plans are the recorded motion of {len(demo.data)} episodes", flush=True)

        horizon = args.decisions * steps_e
        critic = None
        buf = {}
        cursor = {"t": 0}

        @torch.no_grad()
        def act(feeds, mean):
            t = cursor["t"]
            original = graph.evaluate(["action_human"], {**feeds, **released})[0] if anchor.any() else mean
            action = mean + log_std.exp() * torch.randn_like(mean)
            features = critic_features()
            if not buf:
                for key, value in (("history", feeds["obs_history"]), ("goal", feeds["goal_human"]),
                                   ("heading", feeds["human_heading"]), ("action", action), ("original", original),
                                   ("features", features)):
                    buf[key] = torch.zeros(horizon, *value.shape, device=device, dtype=value.dtype)
                for key in ("logp", "reward", "error", "wrist", "rot"):
                    buf[key] = torch.zeros(horizon, n, device=device)
                for key in ("valid", "done"):
                    buf[key] = torch.zeros(horizon, n, dtype=torch.bool, device=device)
            buf["history"][t], buf["goal"][t], buf["heading"][t] = feeds["obs_history"], feeds["goal_human"], feeds["human_heading"]
            buf["action"][t], buf["original"][t], buf["features"][t] = action, original, features
            buf["logp"][t] = torch.distributions.Normal(mean, log_std.exp()).log_prob(action).sum(-1)
            return action

        def after_step(k, stepped, finished, failed, error):
            t = cursor["t"]
            error = torch.nan_to_num(error, nan=1.0, posinf=1.0)
            # Linear: a centimetre of lag costs the same whether the error is two centimetres or six, so slow
            # plans that are realized only in part still give a gradient; the kernel saturates there.
            if args.track_kind == "linear":
                reward = args.track_weight * (1 - error / args.track_sigma).clamp_min(-3.)
            else:
                reward = args.track_weight * torch.exp(-(error / args.track_sigma) ** 2)
            reward = reward - args.fail_penalty * (failed & stepped)
            buf["reward"][t], buf["valid"][t], buf["done"][t], buf["error"][t] = reward, stepped, finished, error
            buf["wrist"][t], buf["rot"][t] = torch.nan_to_num(parts["wrist"], nan=1.0), torch.nan_to_num(parts["rot"], nan=3.0)
            cursor["t"] = t + 1

        tracker.policy, task.step_hook = act, after_step
        obs, state = task.reset()
        trainable = list(policy.parameters()) + [log_std]
        actor_opt = torch.optim.Adam(trainable, lr=args.lr)
        lr = {"actor": args.lr}
        start = 0
        args.out_dir.mkdir(parents=True, exist_ok=True)
        resume = args.out_dir / "s0.pt"
        saved = torch.load(resume, map_location=device, weights_only=True) if resume.exists() else None
        episodes = torch.zeros(8, dtype=torch.float64, device=device)  # count, success, held, entered, thrown, toppled, env_terminated, werr
        clock = time.perf_counter()
        for it in range(1, args.iterations + 1):
            cursor["t"] = 0
            task_reward = torch.zeros(horizon, n, device=device)
            if buf:  # steps a chunk skips (every world ended early) must not keep last iteration's flags
                buf["valid"].zero_()
                buf["done"].zero_()
            for d in range(args.decisions):
                with torch.no_grad():
                    action = torch.randn(n, cfg["action_dim"], device=device).clamp(-scale, scale) / scale
                    for j, actor in enumerate(actors):
                        mine = owner == j
                        mean, _ = actor.get_mean_and_std(obs[mine], training=False)
                        action[mine] = mean.tanh()
                first = cursor["t"]
                transition = task.step(obs, state, action, policy_controlled=True)
                if cursor["t"] != first + steps_e:  # every world ended before the chunk did: pad the rest as idle
                    cursor["t"] = first + steps_e
                # The decision's task reward goes to the last control step each world took in this chunk.
                took = buf["valid"][first:first + steps_e]
                last = first + (took.float().cumsum(0) * took).argmax(0)
                rows = took.any(0)
                task_reward[last[rows], rows.nonzero().flatten()] = transition["reward"][rows]
                stats, done_all = task.finished
                e = stats[done_all]
                if len(e):
                    cols = [task_stats.index(k) for k in ("success", "held", "entered_box", "thrown", "toppled",
                                                         "env_terminated", "wrist_command_error_m")]
                    episodes[0] += len(e)
                    episodes[1:] += e[:, cols].sum(0).double()
                obs, state = task.last_next
                if done_all.any():
                    obs, state = obs.clone(), state.clone()
                    obs[done_all], state[done_all] = task.reset(done_all)
            with torch.no_grad():
                final = critic_features()
                reward = torch.stack((buf["reward"], task_reward), -1) * args.reward_scale  # [T, N, 2]
                valid, done = buf["valid"], buf["done"]
                flat = buf["features"][valid]
                if critic is None:
                    critic = Critic(flat.shape[-1]).to(device)
                    critic.calibrate(flat)
                    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
                    if saved is not None:
                        if args.lora_rank:
                            policy.load_state_dict(saved["lora"])
                            policy.refresh()
                        else:
                            policy.load_weights_dict(saved["tracker"])
                        log_std.copy_(saved["log_std"])
                        critic.load_state_dict(saved["critic"])
                        actor_opt.load_state_dict(saved["actor_opt"])
                        lr["actor"] = saved.get("lr", args.lr)
                        critic_opt.load_state_dict(saved["critic_opt"])
                        start = saved["iteration"]
                        print(f"Resumed {resume} at iteration {start}", flush=True)
                values = critic(buf["features"].flatten(0, 1)).view(horizon, n, 2)
                advantage = torch.zeros_like(values)
                gamma = torch.tensor([args.gamma, args.task_gamma], device=device)
                lam = torch.tensor([args.lam, args.task_lam], device=device)
                gae, nxt = torch.zeros(n, 2, device=device), critic(final)
                for t in reversed(range(horizon)):
                    alive = (~done[t]).float()[:, None]
                    delta = reward[t] + gamma * nxt * alive - values[t]
                    gae = torch.where(valid[t][:, None], delta + gamma * lam * alive * gae, 0.)
                    advantage[t] = gae
                    # An idle step passes the bootstrap value through; a valid step replaces it.
                    nxt = torch.where(valid[t][:, None], values[t], nxt)
                returns = advantage + values
            global_it = start + it
            keep = valid.flatten()
            data = {k: buf[k].flatten(0, 1)[keep] for k in ("history", "goal", "heading", "action", "original", "features", "logp")}
            adv2, ret = advantage.flatten(0, 1)[keep], returns.flatten(0, 1)[keep]
            adv2 = (adv2 - adv2.mean(0)) / adv2.std(0).clamp_min(1e-6)
            adv = adv2[:, 0] + args.task_weight * adv2[:, 1]
            size = len(adv)
            metrics = dict(policy_loss=0., value_loss=0., anchor=0., kl=0., kl_first=0., clip_fraction=0.)
            updates, actor_updates, stop = 0, 0, False
            train_actor = global_it > args.critic_warmup
            for epoch in range(args.epochs):
                for idx in torch.randperm(size, device=device).split(args.minibatch):
                    value_loss = (critic(data["features"][idx]) - ret[idx]).square().mean()
                    critic_opt.zero_grad(set_to_none=True)
                    value_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    critic_opt.step()
                    metrics["value_loss"] += value_loss.item()
                    updates += 1
                    if not train_actor or stop:
                        continue
                    mean = policy(["action_human"], feeds_of(data["history"][idx], data["goal"][idx], data["heading"][idx]))[0]
                    logp = torch.distributions.Normal(mean, log_std.exp()).log_prob(data["action"][idx]).sum(-1)
                    ratio = (logp - data["logp"][idx]).exp()
                    with torch.no_grad():
                        # How far the policy has moved from the one that collected the data (0 before any update).
                        kl = (data["logp"][idx] - logp).mean().item()
                    if actor_updates == 0:
                        metrics["kl_first"] = kl
                    metrics["kl"] = kl
                    # The step size follows the measured KL: a wide pretrained network moves far per Adam step.
                    if kl > 2.0 * args.target_kl:
                        lr["actor"] = max(lr["actor"] / 1.5, args.min_lr)
                        stop = True
                    elif kl < 0.5 * args.target_kl:
                        lr["actor"] = min(lr["actor"] * 1.1, args.max_lr)
                    for group in actor_opt.param_groups:
                        group["lr"] = lr["actor"]
                    if stop:
                        continue
                    actor_updates += 1
                    surrogate = torch.minimum(ratio * adv[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * adv[idx]).mean()
                    anchor_loss = ((mean - data["original"][idx]).square() * anchor).sum(-1).mean()
                    loss = -surrogate + anchor_loss
                    actor_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                    actor_opt.step()
                    if args.lora_rank:
                        policy.refresh()
                    with torch.no_grad():
                        log_std.clamp_(math.log(args.min_std), math.log(args.max_std))
                    metrics["policy_loss"] -= surrogate.item()
                    metrics["anchor"] += anchor_loss.item()
                    metrics["clip_fraction"] += ((ratio - 1).abs() > args.clip).float().mean().item()
            if args.lora_rank:
                policy.refresh()  # an update that stopped after its forward pass left matrices with a graph attached
            if not torch.isfinite(torch.cat([w.flatten() for w in policy.weights])).all():
                raise RuntimeError("Tracker weights became nonfinite")
            if it % args.log_every == 0 or it == args.iterations:
                now = time.perf_counter()
                count = episodes[0].clamp_min(1)
                row = dict(iteration=global_it, control_steps=int(keep.sum()), seconds=round(now - clock, 1),
                           wrist_error_m=buf["error"][valid].mean().item(),
                           wrist_distance_m=buf["wrist"][valid].mean().item(), wrist_angle_rad=buf["rot"][valid].mean().item(),
                           wrist_error_policy_m=buf["error"][:, ~prior_worlds][valid[:, ~prior_worlds]].mean().item(),
                           track_reward=buf["reward"][valid].mean().item(),
                           task_reward_per_decision=task_reward.sum().item() / max(1, n * args.decisions),
                           value_mean=values[valid][:, 0].mean().item(), return_mean=ret[:, 0].mean().item(),
                           task_value_mean=values[valid][:, 1].mean().item(), task_return_mean=ret[:, 1].mean().item(),
                           action_std=log_std.exp().mean().item(), actor_training=train_actor, lr=lr["actor"],
                           actor_updates=actor_updates, value_loss=metrics["value_loss"] / max(updates, 1),
                           kl=metrics["kl"], kl_first=metrics["kl_first"],
                           **{k: metrics[k] / max(actor_updates, 1) for k in ("policy_loss", "anchor", "clip_fraction")},
                           episodes=int(episodes[0].item()),
                           **{name: (episodes[i + 1] / count).item() for i, name in enumerate(
                               ("success", "held", "entered_box", "thrown", "toppled", "env_terminated", "episode_wrist_error_m"))})
                if prior_worlds.any():
                    row["wrist_error_prior_m"] = buf["error"][:, prior_worlds][valid[:, prior_worlds]].mean().item()
                print(json.dumps(row), flush=True)
                episodes.zero_()
                clock = now
            if it % args.save_every == 0 or it == args.iterations:
                ckpt = dict(tracker=policy.weights_dict(), log_std=log_std.detach().cpu(), critic=critic.state_dict(),
                            actor_opt=actor_opt.state_dict(), critic_opt=critic_opt.state_dict(), iteration=global_it,
                            lr=lr["actor"], lora_rank=args.lora_rank, motor_strength=args.motor_strength,
                            action_delay_max=args.action_delay_max, command_drift=args.command_drift,
                            **({"lora": policy.state_dict()} if args.lora_rank else {}),
                            s1=" ".join(map(str, args.s1)), train_parts=args.train_parts, track_weight=args.track_weight,
                            task_weight=args.task_weight, can_extra_mass=args.can_extra_mass, tracker_window=window,
                            intent=args.intent, point_weights=weight.tolist(), wrist_rot_scale=args.wrist_rot_scale)
                atomic_save(ckpt, args.out_dir / "s0.pt")
                if args.snapshot_every and global_it % args.snapshot_every == 0:
                    atomic_save(ckpt, args.out_dir / f"s0-{global_it:06d}.pt")
            if start + it >= args.iterations:
                break
    finally:
        env.close()


task_stats = None


def main():
    global task_stats
    from experiments.train_fivepoint import EPISODE_STATS

    task_stats = EPISODE_STATS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--s1", type=Path, nargs="+", required=True,
                   help="Frozen FlashSAC noise actors (flashsac.pt); several share the worlds equally")
    p.add_argument("--lora-rank", type=int, default=0,
                   help="Train low-rank adapters of this rank on the chosen parts' matrices instead of their weights")
    p.add_argument("--motor-strength", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="Each episode's body motor gains and force limits are scaled by a factor in this range")
    p.add_argument("--command-drift", type=float, default=0.0, metavar="M",
                   help="Move every plan's wrist targets by a random offset per wrist (up to M m horizontally, M/2 "
                        "vertically, held for 1 to 6 decisions): the tracker is rewarded for going where it is told")
    p.add_argument("--action-delay-max", type=int, default=0, metavar="STEPS",
                   help="Each episode's joint targets reach the motors 0..STEPS control steps (20 ms each) late")
    p.add_argument("--fm", type=Path, default=Path("downloads/5points_FM/fivepoints_fm.pt"))
    p.add_argument("--tracker-release", type=Path, default=Path("downloads/morphmimic-v0.1"))
    p.add_argument("--init-tracker-weights", type=Path, help="Start from fine-tuned tracker weights instead of the release")
    p.add_argument("--out-dir", type=Path, default=Path("logs/s0_fivepoint"))
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--fm-batch", type=int, default=256)
    p.add_argument("--iterations", type=int, default=200, help="PPO iterations in total (a resumed run continues to it)")
    p.add_argument("--decisions", type=int, default=4, help="S1 decisions (of eight control steps) per iteration")
    p.add_argument("--episode-seconds", type=float, default=30.)
    p.add_argument("--train-parts", choices=tuple(PARTS), default="all",
                   help="encoder: the human goal encoder (how a command is read); decoder: latent and proprioception to action")
    p.add_argument("--prior-fraction", type=float, default=0.25, help="Worlds driven by the FM prior instead of the noise actor")
    p.add_argument("--can-extra-mass", type=float, default=0.0, help="Each episode's can weighs up to this many kg more")
    p.add_argument("--intent", choices=("s1", "demo"), default="s1",
                   help="Whose plans the tracker follows: the frozen S1's, or the demonstrations' recorded motion")
    p.add_argument("--demo-root", type=Path, default=Path("data/residual_rl/can_pnp"),
                   help="The demonstrations (LeRobot export with derived/keypoints_v1), for --intent demo")
    p.add_argument("--pelvis-weight", type=float, default=0.0, help="Weight of the pelvis in the command error")
    p.add_argument("--ankle-weight", type=float, default=0.0, help="Weight of each ankle in the command error")
    p.add_argument("--wrist-weight", type=float, default=1.0, help="Weight of each wrist in the command error")
    p.add_argument("--wrist-rot-scale", type=float, default=0.0,
                   help="m / rad: the wrist orientation error added to the command error (0: positions only)")
    p.add_argument("--track-weight", type=float, default=1.0)
    p.add_argument("--track-kind", choices=("linear", "kernel"), default="linear")
    p.add_argument("--track-sigma", type=float, default=0.03, help="m: the error at which the linear reward is 0")
    p.add_argument("--task-weight", type=float, default=0.0,
                   help="Weight of the task advantage relative to the tracking advantage (each at unit deviation)")
    p.add_argument("--task-gamma", type=float, default=0.995, help="Discount per control step of the task reward")
    p.add_argument("--task-lam", type=float, default=0.95)
    p.add_argument("--fail-penalty", type=float, default=2.0)
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--anchor-legs", type=float, default=1.0, help="Weight of (action - released policy's action)^2 on the leg joints")
    p.add_argument("--anchor-waist", type=float, default=0.3)
    p.add_argument("--anchor-arms", type=float, default=0.0)
    p.add_argument("--action-std", type=float, default=0.08)
    p.add_argument("--min-std", type=float, default=0.02)
    p.add_argument("--max-std", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-6, help="Initial actor step size; it then follows the measured KL")
    p.add_argument("--min-lr", type=float, default=1e-8)
    p.add_argument("--max-lr", type=float, default=3e-5)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--critic-warmup", type=int, default=10, help="Iterations that train only the critic")
    p.add_argument("--gamma", type=float, default=0.97,
                   help="Discount per control step. An action moves the tracking error for a fraction of a second; "
                        "with a task reward (--task-weight) use a longer horizon, e.g. 0.995")
    p.add_argument("--lam", type=float, default=0.9)
    p.add_argument("--clip", type=float, default=0.1)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=16384)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--snapshot-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    train(p.parse_args())


if __name__ == "__main__":
    main()
