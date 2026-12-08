"""Analysis of the wider-CNN test (D-042, exploratory, four seeds): FLOPs to the targets 0.63 / 0.635, reach, final accuracy and the fit of the training rows.

  python scripts/analyze_wide.py [--out results/processed/wide_j1.csv]
Rules (D-042, fixed before the runs): (1) premise: A fits >= 0.90 of 5,000 training rows; (2) S30 works if it reaches both targets in >= 3 of 4 seeds and its mean
FLOPs at both targets are >= 10% below A's, fails to reach if it reaches the low target in < 2 of 4 seeds, else unclear; (3) R30 minus S30 in final accuracy
(0.3 points); (4) B helps if it reaches both targets in 4 of 4 seeds and its mean FLOPs at both targets are >= 10% below A's. Misses are charged the whole run.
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

TARGETS = (0.63, 0.635)
GROUPS = ("A", "B", "S30", "R30")
EXTRA = ("S30w100",)     # post-hoc group (D-042 amendment): reported, not part of the rules


def load(raw):
    out = {}
    for p in sorted(glob.glob(str(pathlib.Path(raw) / "*.jsonl"))):
        h, rows = load_run(p)
        out.setdefault(h["group"], {})[h["seed"]] = (h, rows)
    return out


def score(rows, t):
    i = crossing_index([r["val_acc"] for r in rows], t, "two")
    return (rows[i]["flops"] if i is not None else rows[-1]["flops"]), i is not None


def verdicts(res):
    v = {}
    A = res["A"]
    v["premise"] = "met" if A["fit"] >= 0.90 else "not met"
    for g, ok_name in (("S30", "works"), ("B", "helps")):
        r = res[g]
        ch = [100 * (r["flops"][t] / A["flops"][t] - 1) for t in TARGETS]
        n = r["n"]
        if g == "S30":
            v[g] = ok_name if all(r["reached"][t] >= 3 for t in TARGETS) and all(c <= -10 for c in ch) else \
                ("fails to reach" if r["reached"][TARGETS[0]] < 2 else "unclear")
        else:
            v[g] = ok_name if all(r["reached"][t] == n for t in TARGETS) and all(c <= -10 for c in ch) else "does not help (or unclear)"
    v["rows"] = 100 * (res["R30"]["final"] - res["S30"]["final"])
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw/wide_j1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = load(REPO / a.raw)
    show = GROUPS + tuple(g for g in EXTRA if g in runs)
    seeds = sorted(set.intersection(*(set(runs[g]) for g in show)))
    print(f"seeds {seeds}; hardware {next(iter(runs['A'].values()))[0]['cpu']}")
    res, rows_out = {}, []
    print(f"{'group':5s} {'final val':>9s} {'fit':>6s} " + " ".join(f"{'GFLOPs@' + str(t):>13s} {'reached':>7s}" for t in TARGETS))
    for g in show:
        sc = {t: [score(runs[g][s][1], t) for s in seeds] for t in TARGETS}
        res[g] = dict(n=len(seeds), final=float(np.mean([runs[g][s][1][-1]["val_acc"] for s in seeds])),
                      fit=float(np.mean([runs[g][s][0]["train_fit"] for s in seeds])),
                      flops={t: float(np.mean([x[0] for x in sc[t]])) for t in TARGETS},
                      reached={t: int(sum(x[1] for x in sc[t])) for t in TARGETS},
                      best=float(np.mean([max(r["val_acc"] for r in runs[g][s][1]) for s in seeds])))
        r = res[g]
        print(f"{g:5s} {r['final']:9.4f} {r['fit']:6.3f} " + " ".join(f"{r['flops'][t] / 1e9:13.0f} {r['reached'][t]:>4d}/{len(seeds)}" for t in TARGETS) + f"   best {r['best']:.4f}")
        rows_out.append(dict(group=g, n=len(seeds), final_val=r["final"], best_val=r["best"], train_fit=r["fit"],
                             **{f"gflops_{t}": r["flops"][t] / 1e9 for t in TARGETS}, **{f"reached_{t}": r["reached"][t] for t in TARGETS}))
    print("\nchange in mean FLOPs against A (descriptive, 4 seeds): " + "; ".join(
        f"{g} " + " / ".join(f"{100 * (res[g]['flops'][t] / res['A']['flops'][t] - 1):+.1f}%" for t in TARGETS) for g in show[1:]))
    v = verdicts(res)
    print(f"\nrules of D-042: premise {v['premise']}; S30 {v['S30']}; B {v['B']}; R30 minus S30 final accuracy {v['rows']:+.1f} points "
          f"({'loss selection lowers accuracy' if v['rows'] >= 0.3 else 'no clear difference' if v['rows'] > -0.3 else 'loss selection helps'})")
    if a.out:
        with open(REPO / a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]), lineterminator="\n")
            w.writeheader(); w.writerows(rows_out)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
