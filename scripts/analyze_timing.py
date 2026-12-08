"""Analysis of the wall-clock study (D-041, exploratory): time to target against FLOPs to target on the same runs.

  python scripts/analyze_timing.py [--threads 1] [--raw results/raw/timing_w1] [--out results/processed/timing_w1.csv]

Reading rule (fixed before the first run, D-041): for each of S30, S20w0, SBT against A1, the paired-bootstrap 95% interval of the
change in mean time to target at both targets (0.97, 0.975): translates if both points <= -15% and both upper ends < 0; partial if
both points < 0 and both upper ends < 0; otherwise does not translate. A run that never reaches a target is charged the whole run.
"""
import argparse
import csv
import glob
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.crossing import DEFAULT_CROSSING, crossing_index
from src.sweep import REPO, load_run, paired_pct_change

TARGETS = (0.97, 0.975)
REF = "A1"
ARMS = ("A1", "S30", "S20w0", "SBT")


def score(rows, target):
    """(train seconds, FLOPs, reached) at the crossing evaluation, or at the end of the run when it never crosses."""
    i = crossing_index([r["val_acc"] for r in rows], target, DEFAULT_CROSSING)
    r = rows[i] if i is not None else rows[-1]
    return r["train_time"], r["flops"], i is not None


def verdict(changes):
    """changes: {target: (point, lo, hi)} of the change in time. 'translates' / 'partial' / 'does not translate'."""
    if all(c[0] <= -15.0 and c[2] < 0 for c in changes.values()):
        return "translates"
    if all(c[0] < 0 and c[2] < 0 for c in changes.values()):
        return "partial"
    return "does not translate"


def load(raw, threads, preload=False):
    out = {}
    for p in sorted(glob.glob(str(pathlib.Path(raw) / f"{threads}t{'_preload' if preload else ''}" / "*.jsonl"))):
        hdr, rows = load_run(p)
        out.setdefault(hdr["arm_name"], {})[hdr["seed"]] = (hdr, rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--raw", default="results/raw/timing_w1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preload", action="store_true", help="reading 2: the runs of `time_to_target.py --preload`")
    a = ap.parse_args()
    runs = load(REPO / a.raw if not pathlib.Path(a.raw).is_absolute() else a.raw, a.threads, a.preload)
    arms = [x for x in ARMS if x in runs]
    seeds = sorted(set.intersection(*(set(runs[x]) for x in arms)))
    print(f"{a.threads} thread(s){', data preloaded' if a.preload else ', data loader included'}; arms {arms}; {len(seeds)} paired seeds {seeds[0]}..{seeds[-1]}")
    cpus = {h["cpu"] for x in arms for h, _ in runs[x].values()}
    if len(cpus) != 1:
        sys.exit(f"the runs come from more than one machine ({sorted(cpus)}): times are not comparable")
    hdr0 = next(iter(runs[arms[0]].values()))[0]
    print(f"machine: {hdr0['cpu']} ({hdr0['logical_cpus']} logical CPUs), torch {hdr0['torch']}, commit {hdr0['git_commit']}"
          f"{' (dirty src/configs)' if hdr0['git_dirty_src_configs'] else ''}")
    S = {x: {t: np.array([score(runs[x][s][1], t) for s in seeds], dtype=float) for t in TARGETS} for x in arms}
    rows_out = []
    print("\nseconds per optimizer update over the whole run (training time without evaluation / updates), mean over seeds")
    spu = {x: np.mean([runs[x][s][1][-1]["train_time"] / runs[x][s][1][-1]["step"] for s in seeds]) for x in arms}
    for x in arms:
        print(f"{x:6s} {1e3 * spu[x]:7.2f} ms   ratio to {REF}: {spu[x] / spu[REF]:.2f}")
        rows_out.append(dict(threads=a.threads, preload=a.preload, comparison="per_update", arm=x, ms_per_update=1e3 * spu[x], ratio_to_A1=spu[x] / spu[REF], n=len(seeds)))
    print(f"\n{'arm':6s} {'target':>6s} {'time s':>8s} {'GFLOPs':>8s} {'reached':>8s} {'eval share':>10s}")
    for x in arms:
        share = np.mean([1 - runs[x][s][1][-1]["train_time"] / runs[x][s][1][-1]["time"] for s in seeds])
        for t in TARGETS:
            sc = S[x][t]
            print(f"{x:6s} {t:6.3f} {sc[:, 0].mean():8.1f} {sc[:, 1].mean() / 1e9:8.1f} {int(sc[:, 2].sum()):>5d}/{len(seeds)} {100 * share:9.1f}%")
            rows_out.append(dict(threads=a.threads, preload=a.preload, comparison="level", arm=x, ref="", target=t, mean_time_s=sc[:, 0].mean(),
                                 mean_gflops=sc[:, 1].mean() / 1e9, reached=int(sc[:, 2].sum()), n=len(seeds)))

    def compare(x, ref):
        ch = {}
        for t in TARGETS:
            tm = paired_pct_change(S[ref][t][:, 0], S[x][t][:, 0], alpha=0.05)
            fl = paired_pct_change(S[ref][t][:, 1], S[x][t][:, 1], alpha=0.05)
            ch[t] = (tm, fl)
        return ch

    pairs = [(x, REF) for x in arms if x != REF] + [(p, q) for p, q in (("S20w0", "S30"), ("S20w0", "SBT")) if p in arms and q in arms]
    print("\nchange in mean time and in mean FLOPs to target (paired bootstrap, 95%), negative = cheaper than the reference")
    for x, ref in pairs:
        ch = compare(x, ref)
        v = verdict({t: ch[t][0] for t in TARGETS}) if ref == REF else "-"
        for t in TARGETS:
            tm, fl = ch[t]
            print(f"{x:6s} vs {ref:5s} {t:.3f}  time {tm[0]:+6.1f}% [{tm[1]:+6.1f},{tm[2]:+6.1f}]   flops {fl[0]:+6.1f}% [{fl[1]:+6.1f},{fl[2]:+6.1f}]"
                  + (f"   rule: {v}" if t == TARGETS[-1] else ""))
            rows_out.append(dict(threads=a.threads, preload=a.preload, comparison="change", arm=x, ref=ref, target=t, time_pct=tm[0], time_lo=tm[1], time_hi=tm[2],
                                 flops_pct=fl[0], flops_lo=fl[1], flops_hi=fl[2], rule=v, n=len(seeds)))
    if a.out:
        keys = sorted({k for r in rows_out for k in r})
        with open(REPO / a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            w.writeheader()
            w.writerows(rows_out)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
