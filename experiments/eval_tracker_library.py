"""The five-point tracker on MorphMimic's own benchmark: does a fine-tuned tracker still track general motion?

Every clip of a MorphMimic subset is played once from its first frame (``morphmimic.eval.benchmark``), through
the human interface with five points, by the released ``action_human`` graph, optionally with fine-tuned weights
(``s0.pt`` of experiments/train_s0_fivepoint.py). The benchmark's environment, goals and metrics are MorphMimic's;
only the policy is replaced: its features are built as ``morphmimic.train.imagination.act_human`` builds them
and normalized inside the graph, as on the robot.

``--meta-ckpt`` is any G1 human-interface training checkpoint of the same code: it only supplies the
benchmark's settings (history length, interface). ``--native`` instead evaluates that checkpoint itself.

    python -m experiments.eval_tracker_library --out DIR [--tracker-weights s0.pt]
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for source in ("supermimic-reproduced/src", "hskill/src", "tasks/can_pnp/src"):
    sys.path.insert(0, str(ROOT / source))
CFS = Path("/mnt/cfs/usr/nyx")


EDGES = (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 10.0)  # m: bins of the size of an 8-step wrist displacement


class WristResponse:
    """How far the wrists go in 8 control steps against how far they are asked to, on the library's own motion.

    Positions are relative to the anchor body in its heading frame (the reference wrist against the reference
    anchor, the robot's wrist against the robot's anchor). Per wrist, every step, with t 8 steps ago:
        ask  = reference(now) - robot(t)      what the clip wants from where the wrist was
        got  = robot(now) - robot(t)
        move = reference(now) - reference(t)  the clip's own displacement
    ``ask`` is the quantity experiments/eval_overcommand.py calls "asked" (a plan frame 8 steps ahead against the
    measured wrist). Sums are kept per bin of |ask| and of |move|: the count, the size and ``got`` along it."""

    def __init__(self, command, steps=8):
        names = list(command.cfg.body_names)
        self.cols = [max(i for i, n in enumerate(names) if side in n and "wrist" in n) for side in ("left", "right")]
        self.command, self.steps, self.t = command, steps, 0
        self.robot = torch.zeros(steps, command.num_envs, 2, 3, device=command.device)
        self.reference = torch.zeros_like(self.robot)
        self.sums = {key: torch.zeros(len(EDGES) - 1, 3, dtype=torch.float64, device=command.device) for key in ("ask", "move")}
        self.edges = torch.tensor(EDGES[1:-1], device=command.device)

    @staticmethod
    def local(pos, anchor_pos, anchor_quat):
        w, x, y, z = anchor_quat.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        d = pos - anchor_pos[:, None]
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        return torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]), -1)

    def record(self, ep_steps):
        c, slot = self.command, self.t % self.steps
        robot = self.local(c.robot_body_pos_w[:, self.cols], c.robot_anchor_pos_w, c.robot_anchor_quat_w)
        reference = self.local(c.body_pos_w[:, self.cols], c.anchor_pos_w, c.anchor_quat_w)
        got = robot - self.robot[slot]
        ok = (ep_steps >= self.steps)[:, None] & (got.norm(dim=-1) < 0.5)  # not across a reset
        for key, wanted in (("ask", reference - self.robot[slot]), ("move", reference - self.reference[slot])):
            size = wanted.norm(dim=-1)
            along = (got * wanted).sum(-1) / size.clamp_min(1e-6)
            keep = ok & (size < 1.0)
            index = torch.bucketize(size[keep], self.edges)
            rows = torch.stack((torch.ones_like(size[keep]), size[keep], along[keep]), -1).double()
            self.sums[key].index_add_(0, index, rows)
        self.robot[slot], self.reference[slot] = robot, reference
        self.t += 1

    def table(self):
        out = {}
        for key, sums in self.sums.items():
            rows = []
            for i, (n, size, along) in enumerate(sums.tolist()):
                rows.append(dict(low_cm=100 * EDGES[i], high_cm=100 * EDGES[i + 1], count=int(n),
                                 asked_cm=100 * size / max(n, 1), got_cm=100 * along / max(n, 1),
                                 ratio=along / size if size else float("nan")))
            out[key] = rows
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--release", type=Path, default=Path("downloads/morphmimic-v0.1"))
    p.add_argument("--tracker-weights", type=Path)
    p.add_argument("--fm", type=Path, default=Path("downloads/5points_FM/fivepoints_fm.pt"),
                   help="Only its inference_source (the five points' names) is read")
    p.add_argument("--native", action="store_true", help="Evaluate --meta-ckpt's own policy instead of the graph")
    p.add_argument("--meta-ckpt", type=Path,
                   default=CFS / "work/HumanoidSkill/runs/nyx-morphmimic-five-1122145731-7a431c/outputs/g1-five/ckpt_60000.pt")
    p.add_argument("--morphmimic-src", type=Path, default=CFS / "code/morphmimic-v0.1/src")
    p.add_argument("--subset-yaml", default=str(CFS / "data/morphmimic/seed_g1_npz50/subsets/7h.yaml"))
    p.add_argument("--human-root", default=str(CFS / "data/morphmimic/seed_g1_npz50/human50"))
    p.add_argument("--robot", default="g1_amber", help="The release's tracker was trained as g1_amber")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    sys.path[:0] = [str(args.morphmimic_src.resolve()), str((args.release / "source").resolve()),
                    str((args.fm.parent / "inference_source").resolve())]
    import morphmimic.eval.benchmark as bench
    from morphmimic.model.human import fixed_human_masks, heading_from_goal, human_features_from_goal

    if not args.native:
        from hskill.s0.official_five_batch import BatchedHumanFive

        tracker = BatchedHumanFive(args.release, 1, 8, 32, device=args.device,
                                   weights=str(args.tracker_weights) if args.tracker_weights else None)
        graph, constants = tracker.graph, tracker.constants
        original = bench.load_policy

        def load_policy(ckpt, device, interface, human_points, kp_horizon, **kwargs):
            _, meta = original(ckpt, device, interface, human_points, kp_horizon, **kwargs)
            if meta.hist_len != tracker.length:
                raise ValueError(f"The graph reads {tracker.length} history frames, the benchmark gives {meta.hist_len}")
            reference = torch.as_tensor(tracker.mask, device=device).bool().flatten()

            @torch.no_grad()
            def policy(obs_hist_flat, goals):
                b = len(obs_hist_flat)
                points, frames, heading = fixed_human_masks(b, human_points, kp_horizon, obs_hist_flat.device)
                if not torch.equal(points[0].flatten(), reference):
                    raise ValueError("The benchmark's five points are not the tracker's")
                raw = goals["goal_kp"]
                feeds = {"obs_history": obs_hist_flat.float(), "goal_human": human_features_from_goal(raw, points).float(),
                         "human_heading": heading_from_goal(raw, points).float(), "human_point_mask": points,
                         "human_frame_mask": frames, "human_heading_mask": heading, **constants}
                return graph.run(["action_human"], feeds)[0]

            name = args.tracker_weights or args.release
            return policy, dataclasses.replace(meta, path=str(name), mode=meta.mode + "-graph")

        bench.load_policy = load_policy

    responses = []

    class Trace(bench.DriftTrace):
        def __init__(self, command):
            super().__init__(command)
            responses.append(WristResponse(command))

        def record(self, ep_steps):
            super().record(ep_steps)
            responses[-1].record(ep_steps)

    bench.DriftTrace = Trace
    frame = bench.evaluate(args.meta_ckpt, args.subset_yaml, args.device, num_envs=args.num_envs, verbose=True,
                           robot=args.robot, interface="human", human_points="five", human_root=args.human_root)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "clips.csv", index=False)
    if responses:
        import json

        table = responses[-1].table()
        (args.out / "response.json").write_text(json.dumps(table, indent=1) + "\n")
        for key, rows in table.items():
            print(f"response {key}:", "  ".join(f"{r['low_cm']:.0f}-{r['high_cm']:.0f}cm n={r['count']} "
                                              f"{r['asked_cm']:.2f}->{r['got_cm']:.2f} ({r['ratio']:.2f})" for r in rows))
    numeric = frame.select_dtypes(["number", "bool"]).astype(float)
    print("columns:", list(frame.columns))
    print("mean over clips:", {k: round(float(v), 4) for k, v in numeric.mean().items()})
    print("median over clips:", {k: round(float(v), 4) for k, v in numeric.median().items()})
    print(f"library: {len(frame)} clips, weights {args.tracker_weights or ('native ' + str(args.meta_ckpt) if args.native else 'released')}")


if __name__ == "__main__":
    main()
