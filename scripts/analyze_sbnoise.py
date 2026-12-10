"""Analysis of the two checks of D-044 (exploratory, 4 seeds each). Rules were fixed before the runs (see D-044).

  python scripts/analyze_sbnoise.py [--out-cnn results/processed/sb_cnn.csv --out-noise results/processed/noise_mnist.csv]
"""
import argparse
import csv
import glob
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.crossing import crossing_index
from src.sweep import REPO, load_run

CNN_TARGETS, NOISE_TARGET = (0.63, 0.635), 0.95


def load(raw):
    out = {}
    for p in sorted(glob.glob(str(REPO / raw / "*.jsonl"))):
        h, rows = load_run(p)
        out.setdefault((h["group"], h["noise"]), {})[h["seed"]] = (h, rows)
    return out


def score(rows, t):
    i = crossing_index([r["val_acc"] for r in rows], t, "two")
    return (rows[i]["flops"] if i is not None else rows[-1]["flops"]), i is not None


def cnn_verdict(res):
    """res[g] = dict(flops={t: mean}, reached={t: n}); SB works / fails to reach / unclear (D-044 part 1)."""
    out = {}
    A = res["A"]
    for g in ("SB2", "SB1"):
        r = res[g]
        ch = [100 * (r["flops"][t] / A["flops"][t] - 1) for t in CNN_TARGETS]
        if all(r["reached"][t] >= 3 for t in CNN_TARGETS) and all(c <= -10 for c in ch):
            out[g] = "works"
        elif r["reached"][CNN_TARGETS[0]] < 2:
            out[g] = "fails to reach"
        else:
            out[g] = "unclear"
    return out


def noise_verdict(final_s30, final_r30):
    gap = 100 * (final_r30 - final_s30)
    return gap, ("noise reproduces the failure" if gap >= 5 else "noise does not" if gap <= 2 else "partial")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-cnn", default=None)
    ap.add_argument("--out-noise", default=None)
    a = ap.parse_args()
    # ---- part 1
    runs = load("results/raw/sb_cnn")
    if runs:
        seeds = sorted(set.intersection(*(set(v) for v in runs.values())))
        print(f"== Part 1: Selective-Backprop on the CIFAR-10 CNN, seeds {seeds}")
        res, rows_out = {}, []
        for g in ("A", "SB2", "SB1"):
            R = runs[(g, 0.0)]
            sc = {t: [score(R[s][1], t) for s in seeds] for t in CNN_TARGETS}
            res[g] = dict(flops={t: float(np.mean([x[0] for x in sc[t]])) for t in CNN_TARGETS}, reached={t: int(sum(x[1] for x in sc[t])) for t in CNN_TARGETS})
            final = float(np.mean([R[s][1][-1]["val_acc"] for s in seeds]))
            sel = float(np.mean([R[s][1][-1].get("sel_rate", 1.0) for s in seeds]))
            print(f"{g:4s} final {final:.4f}  keep rate {sel:.2f}  " + "  ".join(f"GFLOPs@{t} {res[g]['flops'][t] / 1e9:.0f} ({res[g]['reached'][t]}/{len(seeds)})" for t in CNN_TARGETS))
            rows_out.append(dict(group=g, n=len(seeds), final_val=final, keep_rate=sel, **{f"gflops_{t}": res[g]["flops"][t] / 1e9 for t in CNN_TARGETS},
                                 **{f"reached_{t}": res[g]["reached"][t] for t in CNN_TARGETS}))
        for g in ("SB2", "SB1"):
            print(f"{g} vs A: " + " / ".join(f"{100 * (res[g]['flops'][t] / res['A']['flops'][t] - 1):+.1f}%" for t in CNN_TARGETS))
        print("rules of D-044 part 1:", cnn_verdict(res))
        if a.out_cnn:
            with open(REPO / a.out_cnn, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_out[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows_out)
    # ---- part 2
    runs = load("results/raw/noise_mnist")
    if runs:
        seeds = sorted(set.intersection(*(set(v) for v in runs.values())))
        print(f"\n== Part 2: label noise on MNIST, seeds {seeds}")
        rows_out, fin = [], {}
        for p in (0.0, 0.2):
            for g in ("A", "S30", "R30"):
                R = runs[(g, p)]
                f = float(np.mean([R[s][1][-1]["val_acc"] for s in seeds]))
                sc = [score(R[s][1], NOISE_TARGET) for s in seeds]
                fl, rc = float(np.mean([x[0] for x in sc])) / 1e9, int(sum(x[1] for x in sc))
                fin[(g, p)] = f
                print(f"noise {p}  {g:4s} final {f:.4f}  GFLOPs@{NOISE_TARGET} {fl:.1f} ({rc}/{len(seeds)})")
                rows_out.append(dict(noise=p, group=g, n=len(seeds), final_val=f, gflops_target=fl, reached=rc))
        d0 = 100 * (fin[("A", 0.0)] - fin[("S30", 0.0)])
        gap, v = noise_verdict(fin[("S30", 0.2)], fin[("R30", 0.2)])
        print(f"noise 0: A minus S30 final accuracy {d0:+.2f} points (check: within 0.3); noise 0.2: R30 minus S30 {gap:+.1f} points -> {v}")
        if a.out_noise:
            with open(REPO / a.out_noise, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_out[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows_out)


if __name__ == "__main__":
    main()
