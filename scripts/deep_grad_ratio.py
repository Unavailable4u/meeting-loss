"""Check C, premise at the tuned configs (docs/notes/deep-mlp-sgd.md, DR-030): the depth probe measured the gradient-norm ratio first/last layer
with relu and fixed hyperparameters; the tuning then chose tanh for most arms. This prints the same ratio (mean over steps 100 to 500 of a
500-step run of plain autograd) for the TUNED hyperparameters (lr, wd, act, schedule, momentum) of every group of the comparison c1 that has a
deep MLP (A, A2, B, D, S), with the arm replaced by `base` so that only the weak-backprop question is asked, on the probe seeds 3100 and 3101.
Descriptive; it decides nothing and writes results/processed/deep_grad_ratio.csv.

  python scripts/deep_grad_ratio.py
"""
import argparse
import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # run from anywhere

from exploratory import deep

GROUPS = ("A", "A2", "B", "D", "S")


def ratios(tag="c1", seeds=None, steps=500, device="cpu", data=None, groups=GROUPS):
    seeds = tuple(seeds) if seeds is not None else deep.PROBE["seeds"]
    out = {}
    for g in groups:
        cfg = deep.build_config(dict(name=g, seeds=(0,)), tag)
        cfg = {**cfg, "arm": "base"}
        runs = [deep.grad_norms(cfg, s, steps=steps, device=device, data=data) for s in seeds]
        out[g] = dict(act=cfg["act"], lr=cfg["lr"], schedule=cfg.get("lr_schedule"), ratio=[r["ratio"] for r in runs],
                      per_layer=np.mean([r["per_layer"] for r in runs], axis=0).tolist())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="c1")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/processed/deep_grad_ratio.csv")
    args = ap.parse_args()
    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    res = ratios(args.tag, args.seeds, args.steps, device)
    print(f"depth {deep.chosen_depth()['depth']}; gradient-norm ratio first/last layer at the tuned hyperparameters (premise: at most {deep.GRAD_RATIO_MAX})")
    rows = []
    for g, r in res.items():
        m = float(np.mean(r["ratio"]))
        print(f"  {g:3s} act {r['act']:5s} lr {r['lr']:.4f} {r['schedule']:8s} ratio {m:8.4f}  (seeds: {', '.join(f'{x:.4f}' for x in r['ratio'])})  "
              f"{'weak' if m <= deep.GRAD_RATIO_MAX else 'NOT weak'}")
        rows.append(dict(group=g, act=r["act"], lr=r["lr"], ratio=m, **{f"layer{i}": v for i, v in enumerate(r["per_layer"])}))
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
