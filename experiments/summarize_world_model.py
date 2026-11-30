"""Tables from ``experiments/eval_overcommand.py --world-model`` runs: world-model prediction against simulation.

    python -m experiments.summarize_world_model DIR [DIR ...]

DIR is a condition (a directory of batch_*.npz) or a directory of conditions. One row per condition and hand
state at the decision (empty / holding the can), over the decisions whose eight steps stayed in the episode:

- moved: how far the body really moved over the plan's executed steps. Predicting "no motion" errs by this much.
- model: error of the world model at the last executed step, on the actions the tracker took in simulation.
- chain: the same for tracker network + world model alone (no simulated future).
- skill = 1 - sum |error|^2 / sum |moved|^2 (1: exact, 0: no better than "no motion").
- joints: RMS over the 29 joints of moved / model / chain (rad).
- realized: the right wrist's motion along the direction the plan asks for, as a share of the asked distance
  (decisions asking for more than 2 cm): in simulation, and as the chain predicts it. r is the correlation of
  the two over those decisions.
- a0: largest difference between the chain's first action and the tracker's in simulation (a check of the
  chain's inputs: it should be numerical noise).
"""
import argparse
from pathlib import Path

import numpy as np

BODY = {"pelvis": 0, "left wrist": 1, "right wrist": 2}


def condition(path):
    """Per hand state: arrays over the usable decisions of every batch file of ``path``."""
    rows = {"empty": {}, "holding": {}}
    for file in sorted(path.glob("batch_*.npz")):
        with np.load(file) as archive:
            if "wm_actual" not in archive:
                return None
            d = {key: archive[key] for key in ("execute_steps", "valid", "held", "plans", *(k for k in archive if k.startswith("wm_")))}
        e = int(d["execute_steps"])
        actual, valid, held = d["wm_actual"], d["valid"], d["held"]
        for c in range(actual.shape[0]):
            s = c * e
            if s + e >= len(valid):
                break
            ok = valid[s] & valid[s + e] & np.isfinite(actual[c]).all((1, 2, 3)) & np.isfinite(d["wm_chain"][c]).all((1, 2, 3))
            for name, mask in (("empty", ok & ~held[s]), ("holding", ok & held[s])):
                acc = rows[name]
                start, end = actual[c, mask, 0], actual[c, mask, e]
                values = dict(moved=end - start, model=d["wm_model"][c, mask, e - 1] - end,
                              chain=d["wm_chain"][c, mask, e - 1] - end, joint_moved=d["wm_joint_moved"][c, mask],
                              joint_model=d["wm_joint_model"][c, mask], joint_chain=d["wm_joint_chain"][c, mask],
                              action0=d["wm_action0"][c, mask])
                ask = d["plans"][c, mask, e] - start[:, 2]
                size = np.linalg.norm(ask, axis=-1)
                far = size > 0.02
                unit = ask[far] / size[far, None]
                values.update(ask=size[far], along=((end - start)[far, 2] * unit).sum(-1),
                              along_chain=((d["wm_chain"][c, mask, e - 1] - start)[far, 2] * unit).sum(-1))
                for key, value in values.items():
                    acc.setdefault(key, []).append(value)
    return {name: {k: np.concatenate(v) for k, v in acc.items()} for name, acc in rows.items() if acc}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", type=Path, nargs="+")
    args = p.parse_args()
    print("| condition | hand | decisions | body | moved cm | model cm | chain cm | model skill | chain skill | "
          "joints moved / model / chain rad | realized sim | realized chain | r | a0 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for root in args.roots:
        paths = [root] if list(root.glob("batch_*.npz")) else sorted(d for d in root.iterdir() if d.is_dir())
        for path in paths:
            rows = condition(path)
            for hand, a in (rows or {}).items():
                n = len(a["moved"])
                if not n:
                    continue
                joints = " / ".join(f"{np.sqrt((a[k] ** 2).mean()):.3f}" for k in ("joint_moved", "joint_model", "joint_chain"))
                share = lambda k: a[k].sum() / a["ask"].sum() if len(a["ask"]) else float("nan")  # noqa: E731
                r = np.corrcoef(a["along"], a["along_chain"])[0, 1] if len(a["ask"]) > 2 else float("nan")
                for body, b in BODY.items():
                    size = lambda k: np.linalg.norm(a[k][:, b], axis=-1)  # noqa: E731
                    skill = lambda k: 1 - (size(k) ** 2).sum() / (size("moved") ** 2).sum()  # noqa: E731
                    extra = (f"{joints} | {share('along'):.2f} | {share('along_chain'):.2f} | {r:.2f} | "
                             f"{a['action0'].max():.1e}" if body == "right wrist" else " | | | | ")
                    print(f"| {path.parent.name + '/' + path.name if len(paths) == 1 else path.name} | {hand} | {n} | {body} | "
                          f"{100 * size('moved').mean():.2f} | {100 * size('model').mean():.2f} | "
                          f"{100 * size('chain').mean():.2f} | {skill('model'):.2f} | {skill('chain'):.2f} | {extra} |")


if __name__ == "__main__":
    main()
