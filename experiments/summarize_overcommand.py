"""Tables from experiments/eval_overcommand.py runs: outcome and command-versus-execution offsets.

    python -m experiments.summarize_overcommand logs/overcommand/PLACE_REACH

Per condition (a directory of batch_*.npz), over the steps of live episodes:

- placed: episodes placed / episodes, with the 95% Wilson interval; time: median seconds of the placed ones.
- jump: |plan frame 0 - wrist at the planning step|. Plan frame 0 is the planning step itself, so a plan
  that starts where the hand is has jump 0.
- track: |plan frame k+1 - wrist after execution step k| (the frame the official window leads with).
- ask / got: per decision, how far the plan moves the wrist over the executed prefix (plan frame E minus
  the wrist now) and how far the wrist moved over those E steps; realized = the moved distance along
  the asked direction as a share of the asked distance (decisions asking for more than 2 cm).
- reach: |last plan frame - wrist now|, the motion the whole plan asks for.
- at release (first open command of a live episode): plan frame minus wrist, up and towards the box.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p + z * z / (2 * n)) / d - half, (p + z * z / (2 * n)) / d + half


def condition(path):
    files = sorted(path.glob("batch_*.npz"))
    if not files:
        return None
    acc = dict(jump=[], track=[], ask=[], got=[], along=[], reach=[], rel_up=[], rel_in=[], time=[])
    outcomes = {}
    for file in files:
        d = np.load(file)
        e, dt = int(d["execute_steps"]), float(d["step_dt"])
        wrist, plans, valid = d["wrist"], d["plans"], d["valid"]
        ticks, n = wrist.shape[0] - 1, wrist.shape[1]
        for label, count in zip(*np.unique(d["outcome"], return_counts=True)):
            outcomes[str(label)] = outcomes.get(str(label), 0) + int(count)
        acc["time"] += (d["end_step"][d["outcome"] == "placed"] * dt).tolist()
        for c in range(plans.shape[0]):
            s = c * e
            planned = valid[s] & np.isfinite(plans[c, :, 0, 0])
            if not planned.any():
                continue
            now = wrist[s]
            acc["jump"] += np.linalg.norm(plans[c, :, 0] - now, axis=-1)[planned].tolist()
            acc["reach"] += np.linalg.norm(plans[c, :, -1] - now, axis=-1)[planned].tolist()
            for k in range(min(e, ticks - s)):
                m = planned & valid[s + k + 1]
                acc["track"] += np.linalg.norm(plans[c, :, k + 1] - wrist[s + k + 1], axis=-1)[m].tolist()
            if s + e <= ticks:
                m = planned & valid[s + e]
                ask, got = (plans[c, :, e] - now)[m], (wrist[s + e] - now)[m]
                size = np.linalg.norm(ask, axis=-1)
                acc["ask"] += size.tolist()
                acc["got"] += np.linalg.norm(got, axis=-1).tolist()
                far = size > 0.02
                acc["along"] += list(zip(((got * ask).sum(-1) / size.clip(1e-9))[far].tolist(), size[far].tolist()))
        for j in range(n):
            opened = np.flatnonzero(d["open_cmd"][:, j] & valid[:-1, j] & d["held"][:-1, j])
            if len(opened):
                i = int(opened[0])
                c, k = divmod(i, e)
                diff = plans[c, j, k] - wrist[i, j]
                inward = d["rim"][j, :2] - wrist[i, j, :2]
                acc["rel_up"].append(diff[2])
                acc["rel_in"].append(float(diff[:2] @ inward / max(np.linalg.norm(inward), 1e-9)))
    total = sum(outcomes.values())
    placed = outcomes.get("placed", 0)
    low, high = wilson(placed, total)
    along = np.array(acc["along"]) if acc["along"] else np.zeros((0, 2))

    def cm(key, stat=np.mean):
        return float(100 * stat(acc[key])) if acc[key] else float("nan")

    return dict(episodes=total, placed=placed, placed_rate=placed / total, placed_low=low, placed_high=high,
                outcomes=outcomes, time_s=float(np.median(acc["time"])) if acc["time"] else float("nan"),
                jump_cm=cm("jump"), track_cm=cm("track"), ask_cm=cm("ask"), got_cm=cm("got"),
                realized=float(along[:, 0].sum() / along[:, 1].sum()) if len(along) else float("nan"),
                reach_cm=cm("reach"), release_up_cm=cm("rel_up"), release_in_cm=cm("rel_in"),
                releases=len(acc["rel_up"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, help="Directory of condition directories (one start phase)")
    args = p.parse_args()
    rows = {d.name: r for d in sorted(args.root.iterdir()) if d.is_dir() and (r := condition(d)) is not None}
    (args.root / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"| condition | placed | 95% | time s | jump cm | track cm | ask cm | got cm | realized | reach cm | "
          f"release up cm | release in cm | other outcomes |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, r in rows.items():
        other = ", ".join(f"{k} {v}" for k, v in r["outcomes"].items() if k != "placed")
        print(f"| {name} | {r['placed']}/{r['episodes']} | {100 * r['placed_low']:.0f}-{100 * r['placed_high']:.0f} | "
              f"{r['time_s']:.2f} | {r['jump_cm']:.1f} | {r['track_cm']:.1f} | {r['ask_cm']:.1f} | {r['got_cm']:.1f} | "
              f"{r['realized']:.2f} | {r['reach_cm']:.1f} | {r['release_up_cm']:.1f} | {r['release_in_cm']:.1f} | {other} |")


if __name__ == "__main__":
    main()
