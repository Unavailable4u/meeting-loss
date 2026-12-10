"""Analysis of the per-row loss study (D-046, exploratory). Rules were fixed before the runs (see D-046).

  python scripts/analyze_rowloss.py [--out results/processed/rowloss.csv]
Long-format CSV: condition, step, metric, value.
"""
import argparse
import csv
import glob
import itertools
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.sweep import REPO

TOP, TAU, CORE_MIN = 0.30, 0.05, 9


def load(raw="results/raw/rowloss"):
    out = {}
    for p in sorted(glob.glob(str(REPO / raw / "*.npz"))):
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        out.setdefault(meta["condition"], {})[meta["seed"]] = dict(
            loss=z["loss"].astype(np.float32), steps=z["steps"], flipped=z["flipped"], y=z["y_train"], acc=meta["final_val_acc"])
    return out


def top_mask(v, frac=TOP):
    """Boolean mask of the round(frac * n) largest values of v."""
    k = int(round(frac * len(v)))
    m = np.zeros(len(v), bool)
    m[np.argpartition(-v, k - 1)[:k]] = True
    return m


def ranks(v):
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r


def stability(losses):
    """losses: seeds x rows at one checkpoint. Mean pairwise Jaccard of the top sets, mean Spearman, core share and its chance value."""
    tops = [top_mask(l) for l in losses]
    J = np.mean([(a & b).sum() / (a | b).sum() for a, b in itertools.combinations(tops, 2)])
    rho = np.corrcoef(np.stack([ranks(l) for l in losses]))
    n = len(losses)
    count = np.sum(tops, axis=0)
    chance = sum(math.comb(n, k) * TOP ** k * (1 - TOP) ** (n - k) for k in range(min(CORE_MIN, n), n + 1))
    return dict(jaccard=J, spearman=rho[np.triu_indices(n, 1)].mean(), core_share=float((count >= CORE_MIN).mean()),
                core_chance=chance, never_share=float((count == 0).mean()))


def calibration(losses, flipped):
    """losses: seeds x rows (labels as trained on); mean recall and precision of the flipped rows in the top set."""
    rec, prec = [], []
    for l in losses:
        t = top_mask(l)
        hit = (t & flipped).sum()
        rec.append(hit / flipped.sum())
        prec.append(hit / t.sum())
    return dict(recall=float(np.mean(rec)), precision=float(np.mean(prec)))


def suspects(losses, tau=TAU):
    """Mean probability of the row's label over seeds below tau."""
    return np.exp(-losses).mean(axis=0) < tau


def stability_verdict(J):
    return "stable" if J >= 0.5 else ("seed-specific" if J < 0.3 else "partly stable")


def calibration_verdict(R):
    return "finds flipped rows" if R >= 0.8 else ("does not" if R < 0.5 else "partly")


def noise_verdict(s, d):
    if d < 0.5:
        return "measure not valid"
    return "mostly not noise-like" if s < 0.10 else ("noise-like" if s >= 0.25 else "unclear")


def analyse(res):
    rows, summary = [], {}
    C, N = res["C"], res["N10"]
    steps = next(iter(C.values()))["steps"]
    Cl = np.stack([C[s]["loss"] for s in sorted(C)])           # seeds x checkpoints x rows
    Nl = np.stack([N[s]["loss"] for s in sorted(N)])
    flipped = next(iter(N.values()))["flipped"]
    for k, st in enumerate(steps):
        for m, v in stability(Cl[:, k]).items():
            rows.append(("C", int(st), m, v))
        cal = calibration(Nl[:, k], flipped)
        for m, v in cal.items():
            rows.append(("N10", int(st), m, v))
        rows.append(("N10", int(st), "stability_jaccard", stability(Nl[:, k])["jaccard"]))
    last = len(steps) - 1
    st_c = stability(Cl[:, last])
    cal = calibration(Nl[:, last], flipped)
    sus_c, sus_n = suspects(Cl[:, last]), suspects(Nl[:, last])
    top_c = top_mask(Cl[:, last].mean(axis=0))
    s, d = float(sus_c[top_c].mean()), float(sus_n[flipped].mean())
    extra = dict(suspect_share_all_C=float(sus_c.mean()), suspect_share_top30_C=s, detection_flipped_N10=d,
                 suspect_nonflipped_N10=float(sus_n[~flipped].mean()),
                 median_loss_top30_C=float(np.median(np.sort(Cl[:, last].mean(axis=0))[-int(TOP * Cl.shape[2]):])),
                 median_loss_flipped_N10=float(np.median(Nl[:, last].mean(axis=0)[flipped])),
                 median_loss_unflipped_N10=float(np.median(Nl[:, last].mean(axis=0)[~flipped])),
                 mean_val_acc_C=float(np.mean([C[x]["acc"] for x in C])), mean_val_acc_N10=float(np.mean([N[x]["acc"] for x in N])))
    # post-hoc descriptives (added after seeing that the tau = 0.05 detector missed 89% of the flipped rows; not part of D-046's rules):
    # how many clean rows have a mean loss as high as the median flipped row, and the quantiles of the mean loss in C
    cm, nm = Cl[:, last].mean(axis=0), Nl[:, last].mean(axis=0)
    thr = float(np.median(nm[flipped]))
    extra["posthoc_clean_share_above_flipped_median"] = float((cm >= thr).mean())
    extra["posthoc_flipped_share_above_flipped_median"] = float((nm[flipped] >= thr).mean())      # 0.5 by construction
    extra["posthoc_unflipped_N10_share_above_flipped_median"] = float((nm[~flipped] >= thr).mean())
    for q in (50, 70, 90, 99):
        extra[f"posthoc_mean_loss_q{q}_C"] = float(np.percentile(cm, q))
        extra[f"posthoc_mean_loss_q{q}_flipped_N10"] = float(np.percentile(nm[flipped], q))
    ycls = next(iter(C.values()))["y"]
    for c in range(10):
        extra[f"suspect_share_class{c}_C"] = float(sus_c[ycls == c].mean())
    for m, v in extra.items():
        rows.append(("both", int(steps[last]), m, v))
    summary = dict(step=int(steps[last]), jaccard=st_c["jaccard"], stability=stability_verdict(st_c["jaccard"]),
                   recall=cal["recall"], calibration=calibration_verdict(cal["recall"]), s=s, d=d, noise=noise_verdict(s, d),
                   n_seeds=(Cl.shape[0], Nl.shape[0]), **{k: v for k, v in st_c.items() if k != "jaccard"}, precision=cal["precision"])
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results/processed/rowloss.csv"))
    a = ap.parse_args()
    rows, summary = analyse(load())
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["condition", "step", "metric", "value"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], f"{r[3]:.6g}"])
    for k, v in summary.items():
        print(f"{k:16s} {v}")


if __name__ == "__main__":
    main()
