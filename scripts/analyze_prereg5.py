"""Pre-registered analysis of prereg-v5 (D-038): H14 (CIFAR-10 pixels, MLP) and H15 (CIFAR-10 images, small CNN), deep supervision B against the
second tuning of the baseline A2.

  python scripts/analyze_prereg5.py                          # reads configs/prereg_v5_plan.yaml and its out_dir
  python scripts/analyze_prereg5.py --setting G              # one setting only (use while the other is still running; descriptive until both are done)

Refuses to run if a group lacks any of its seeds or a run did not finish its horizon. The rules are those of src/prereg5.py (margin 5%, intervals at
alpha = 0.05 / 2, i.e. 97.5%; a positive verdict needs the reach condition and the accuracy non-inferiority). The report also lists the git commits
and `git_dirty` flags found in the run headers: more than one commit, or a dirty tree, is printed as a warning and must be explained in the
experiment entry. Writes results/processed/prereg_v5.csv (only for the full analysis).
"""
import argparse
import csv
import glob
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # run from anywhere

from src import prereg5
from src.final import load_plan, plan_meta
from src.sweep import REPO, load_run, score_run


def load_scores(plan_path, repo=REPO, settings=None):
    """Scores of every group of the plan (of the given settings only, e.g. ("G",)): {group: {seed: {target: score dict, "final": acc}}}."""
    groups = [g for g in load_plan(plan_path, repo=repo) if settings is None or prereg5.setting_of(g["name"]) in settings]
    meta = plan_meta(plan_path)
    runs, problems, prov = {}, [], {}
    for g in groups:
        stage, arm = g["cfg"]["stage"], g["cfg"]["arm"]
        files = glob.glob(str(pathlib.Path(meta["out_dir"]) / f"*_{stage}_{arm}_s*.jsonl"))
        by_seed = {}
        for p in files:
            hdr, rows = load_run(p)
            seed = hdr["config"]["seed"]
            if seed in by_seed:
                raise ValueError(f"group {g['name']}: seed {seed} appears twice ({p})")
            if rows[-1]["step"] != hdr["config"]["max_steps"]:
                problems.append(f"unfinished: {g['name']} seed {seed} stopped at step {rows[-1]['step']} of {hdr['config']['max_steps']}")
            by_seed[seed] = rows
            key = (hdr.get("git_commit"), hdr.get("git_dirty"))
            prov[key] = prov.get(key, 0) + 1
        miss = sorted(set(g["seeds"]) - set(by_seed))
        if miss:
            problems.append(f"missing: group {g['name']} lacks seeds {miss}")
        runs[g["name"]] = {s: r for s, r in by_seed.items() if s in g["seeds"]}
    if problems:
        kind = "missing runs" if any(p.startswith("missing") for p in problems) else "unfinished runs"
        raise ValueError(f"{kind}; the pre-registered analysis needs every group complete:\n  " + "\n  ".join(problems[:12]))
    scores = {}
    for g in groups:
        targets = prereg5.targets_of(prereg5.setting_of(g["name"]))
        scores[g["name"]] = {}
        for s, rows in runs[g["name"]].items():
            per = {t: score_run(rows, t) for t in targets}
            per["final"] = float(np.mean([r["val_acc"] for r in rows[-prereg5.LATE_K:]]))
            scores[g["name"]][s] = per
    return scores, meta, prov


def analyze(plan_path, repo=REPO, n_boot=10000, settings=None):
    prereg5.check_targets(repo)
    scores, meta, prov = load_scores(plan_path, repo, settings)
    res = prereg5.analyze_all(scores, n_boot=n_boot)
    out = dict(settings=res, provenance={f"{c}|dirty={d}": n for (c, d), n in sorted(prov.items(), key=lambda kv: str(kv[0]))},
               provenance_ok=len(prov) == 1 and all(d is False for (_, d) in prov), complete=set(res) == set(prereg5.SETTINGS))
    return out


def _fmt(c):
    return f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"


def report(out):
    L = [f"prereg-v5 (D-038): margin {prereg5.MARGIN:.0f}%; {100 * (1 - prereg5.ALPHA):.1f}% paired-bootstrap intervals (alpha {prereg5.ALPHA:.3f} = 0.05 / 2); "
         f"reach >= {100 * prereg5.REACH_MIN:.0f}% of seeds at both targets; accuracy non-inferiority {-prereg5.ACC_TOL_PTS} points; no re-tuning shift"]
    if not out["complete"]:
        L.append("NOTE: only part of the plan was analysed; this is descriptive, the pre-registered analysis needs both settings.")
    if not out["provenance_ok"]:
        L.append("WARNING: run headers do not show one clean commit: " + "; ".join(f"{k} x{c}" for k, c in out["provenance"].items()))
    else:
        L.append("run headers: " + "; ".join(f"{k} x{c}" for k, c in out["provenance"].items()))
    for key, r in out["settings"].items():
        s = prereg5.SETTINGS[key]
        n = len(r["seeds"])
        L.append(f"\n{r['hypothesis']}: {s['label']}; {s['primary']} versus {s['reference']}; {n} paired seeds {r['seeds'][0]} to {r['seeds'][-1]}; targets {tuple(r['targets'])}")
        for t, row in r["per_target"].items():
            L.append(f"  target {t}: {_fmt((row['point'], row['lo'], row['hi']))}, cheaper in {row['n_better']} of {row['n_seeds']} seeds, "
                     f"{s['primary']} reached {row['reached']} of {n} ({s['reference']}: {row['reached_ref']}) -> {row['verdict']}")
        a = r["accuracy"]
        L.append(f"  final accuracy {s['primary']} minus {s['reference']}: {_fmt((a['point'], a['lo'], a['hi']))} points; non-inferior (lower end above {a['tol']}): {a['non_inferior']}")
        L.append(f"  reach condition met: {r['reach_ok']}")
        L.append(f"  VERDICT {r['hypothesis']}: {r['overall']}")
        L.append("  noise floor (max / min of the mean FLOPs-to-target over the two tunings of A): " + ", ".join(f"{t}: {v:.3f}" for t, v in r["noise_floor"].items()))
        L.append(f"  descriptive (mean GFLOPs; reached; change against {s['reference']} and against {s['primary']}, %; final accuracy)")
        for g, d in r["descriptive"].items():
            acc = f"{d['final_acc']:.4f}" + (f" ({_fmt(d['acc_vs_ref'])} pts vs ref)" if "acc_vs_ref" in d else "")
            for t in r["targets"]:
                x = d[t]
                a1 = _fmt(x["vs_ref"]) if "vs_ref" in x else "(reference)"
                a2 = _fmt(x["vs_primary"]) if "vs_primary" in x else "(primary)"
                L.append(f"    {g:>5} {t}: {x['mean_gflops']:7.1f} GFLOPs, reached {x['n_reached']:>2}/{n}, vs ref {a1:>24}, vs primary {a2:>24}, acc {acc}")
    return "\n".join(L)


def write_csv(out, path):
    rows = []
    for key, r in out["settings"].items():
        for g, d in r["descriptive"].items():
            for t in r["targets"]:
                x = d[t]
                row = dict(setting=key, group=g, target=t, mean_gflops=x["mean_gflops"], n_reached=x["n_reached"], final_acc=d["final_acc"])
                for k in ("vs_ref", "vs_primary"):
                    if k in x:
                        row.update({f"{k}_pct": x[k][0], f"{k}_lo": x[k][1], f"{k}_hi": x[k][2]})
                if "acc_vs_ref" in d:
                    row.update(acc_vs_ref_pts=d["acc_vs_ref"][0], acc_lo=d["acc_vs_ref"][1], acc_hi=d["acc_vs_ref"][2])
                rows.append(row)
        for t, x in r["per_target"].items():
            rows.append(dict(setting=key, group=r["hypothesis"], target=t, pct=x["point"], lo=x["lo"], hi=x["hi"], verdict=x["verdict"], margin=r["margin"],
                             n_better=x["n_better"], n_reached=x["reached"], overall=r["overall"], reach_ok=r["reach_ok"]))
        a = r["accuracy"]
        rows.append(dict(setting=key, group=r["hypothesis"] + "_accuracy", pct=a["point"], lo=a["lo"], hi=a["hi"], verdict=str(a["non_inferior"]), margin=a["tol"]))
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default="configs/prereg_v5_plan.yaml")
    ap.add_argument("--setting", choices=sorted(prereg5.SETTINGS), nargs="+", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="results/processed/prereg_v5.csv")
    args = ap.parse_args()
    out = analyze(args.plan, n_boot=args.n_boot, settings=args.setting)
    print(report(out))
    if out["complete"]:
        write_csv(out, args.out)


if __name__ == "__main__":
    main()
