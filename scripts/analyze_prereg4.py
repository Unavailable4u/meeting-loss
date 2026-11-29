"""Pre-registered analysis of prereg-v4 (D-034): H11, H12, H13, the re-tuning shift of A, the accuracy comparison, the noise floor and the
descriptive groups.

  python scripts/analyze_prereg4.py                          # reads configs/prereg_v4_plan.yaml and its out_dir
  python scripts/analyze_prereg4.py --shift-rule max_abs     # only to see what another rule would give (descriptive)

Refuses to run if any group lacks any of its seeds or any run did not finish its horizon. The rules are those of src/prereg4.py (intervals at
alpha = 0.05 / 3, i.e. 98.33%; a positive verdict needs the reach condition, and H11 also the accuracy non-inferiority); the shift rule is the
plan's unless --shift-rule is given (then the output says so and the verdict is not the pre-registered one). The report also lists the git
commits and `git_dirty` flags found in the run headers: more than one commit, or a dirty tree, is printed as a warning and must be explained in
the experiment entry. Writes results/processed/prereg_v4.csv.
"""
import argparse
import csv
import glob
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # run from anywhere

from src import prereg4
from src.final import load_plan, plan_meta
from src.sweep import REPO, load_run, score_run


def load_scores(plan_path, repo=REPO):
    groups = load_plan(plan_path, repo=repo)
    meta = plan_meta(plan_path)
    runs, roles, problems, prov = {}, {}, [], {}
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
        roles[g["name"]] = g["role"]
    if problems:
        kind = "missing runs" if any(p.startswith("missing") for p in problems) else "unfinished runs"
        raise ValueError(f"{kind}; the pre-registered analysis needs every group complete:\n  " + "\n  ".join(problems[:12]))
    scores = {}
    for g in groups:
        scores[g["name"]] = {}
        for s, rows in runs[g["name"]].items():
            per = {t: score_run(rows, t) for t in prereg4.TARGETS}
            per["final"] = float(np.mean([r["val_acc"] for r in rows[-prereg4.LATE_K:]]))
            scores[g["name"]][s] = per
    return scores, roles, meta, prov


def analyze(plan_path, repo=REPO, n_boot=10000, shift_rule=None):
    prereg4.check_targets(repo)
    scores, roles, meta, prov = load_scores(plan_path, repo)
    rule = shift_rule or meta["shift_rule"]
    res = prereg4.h11_h13(scores, roles, rule, n_boot=n_boot)
    res["pre_registered_rule"] = shift_rule is None
    res["provenance"] = {f"{c}|dirty={d}": n for (c, d), n in sorted(prov.items(), key=lambda kv: str(kv[0]))}
    res["provenance_ok"] = len(prov) == 1 and all(d is False for (_, d) in prov)
    return res


def _fmt(c):
    return f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"


def report(res):
    n = len(res["seeds"])
    L = [f"prereg-v4 (D-034): {n} paired seeds {res['seeds'][0]} to {res['seeds'][-1]}; targets {prereg4.TARGETS}; "
         f"{100 * (1 - res['alpha']):.2f}% paired-bootstrap intervals (alpha {res['alpha']:.4f} = 0.05 / 3); shift rule {res['shift_rule']}"
         + ("" if res["pre_registered_rule"] else "  (NOT the pre-registered rule: descriptive)")]
    if not res["provenance_ok"]:
        L.append("WARNING: run headers do not show one clean commit: " + "; ".join(f"{k} x{c}" for k, c in res["provenance"].items()))
    else:
        L.append("run headers: " + "; ".join(f"{k} x{c}" for k, c in res["provenance"].items()))
    what = {"H11": "S30 versus A, margin 15%, shift rule, reach >= 80% of seeds at both targets, accuracy non-inferiority -0.3 points",
            "H12": "S30 versus the tuned shallow network S, margin 10%, reach >= 80%",
            "H13": "S30 versus the tuned Selective-Backprop SBT (uncached count), margin 15%, reach >= 80%"}
    for h in ("H11", "H12", "H13"):
        L.append(f"\n{h}: {what[h]}")
        for t, r in res[h]["per_target"].items():
            sh = "" if r["shift"] is None else f", shift {r['shift']:.1f}%"
            L.append(f"  target {t}: {_fmt((r['point'], r['lo'], r['hi']))}{sh}, cheaper in {r['n_better']} of {r['n_seeds']} seeds, S30 reached {r['reached']} of {r['n_seeds']} -> {r['verdict']}")
        if h == "H11":
            a = res[h]["accuracy"]
            L.append(f"  final accuracy S30 minus A: {_fmt((a['point'], a['lo'], a['hi']))} points; non-inferior (lower end above {a['tol']}): {a['non_inferior']}")
        L.append(f"  reach condition met: {res[h]['reach_ok']}")
        L.append(f"  VERDICT {h}: {res[h]['overall']}")
    L.append("\nre-tuning shift of A (paired change of each further tuning against A, %): " + "; ".join(
        f"{t}: " + ", ".join(f"{g} {c:+.1f}" for g, c in res["shift_changes"][t].items()) + f" -> shift {res['shift'][t]:.1f}" for t in prereg4.TARGETS))
    L.append("noise floor (max / min of the mean FLOPs-to-target over A and A2): " + ", ".join(f"{t}: {r:.3f}" for t, r in res["noise_floor"].items()))
    L.append("\ndescriptive (mean GFLOPs; reached of the seeds; change against A and against S30, %; final accuracy and its difference to A in points)")
    for g, d in res["descriptive"].items():
        acc = f"{d['final_acc']:.4f}" + (f" ({_fmt(d['acc_vs_A'])} pts vs A)" if "acc_vs_A" in d else "")
        for t in prereg4.TARGETS:
            r = d[t]
            a = _fmt(r["vs_A"]) if "vs_A" in r else "(reference)"
            s = _fmt(r["vs_S30"]) if "vs_S30" in r else "(S30)"
            L.append(f"  {g:>4} {res['groups'][g]:>11} {t}: {r['mean_gflops']:7.1f} GFLOPs, reached {r['n_reached']:>2}/{n}, vs A {a:>24}, vs S30 {s:>24}, acc {acc}")
    return "\n".join(L)


def write_csv(res, path):
    rows = []
    for g, d in res["descriptive"].items():
        for t in prereg4.TARGETS:
            r = d[t]
            row = dict(group=g, role=res["groups"][g], target=t, mean_gflops=r["mean_gflops"], n_reached=r["n_reached"], final_acc=d["final_acc"])
            for key in ("vs_A", "vs_S30"):
                if key in r:
                    row.update({f"{key}_pct": r[key][0], f"{key}_lo": r[key][1], f"{key}_hi": r[key][2]})
            if "acc_vs_A" in d:
                row.update(acc_vs_A_pts=d["acc_vs_A"][0], acc_lo=d["acc_vs_A"][1], acc_hi=d["acc_vs_A"][2])
            rows.append(row)
    for h in ("H11", "H12", "H13"):
        for t, r in res[h]["per_target"].items():
            rows.append(dict(group=h, role="hypothesis", target=t, pct=r["point"], lo=r["lo"], hi=r["hi"], verdict=r["verdict"], shift=r["shift"],
                             margin=res[h]["margin"], n_better=r["n_better"], n_reached=r["reached"], overall=res[h]["overall"], reach_ok=res[h]["reach_ok"]))
    a = res["H11"]["accuracy"]
    rows.append(dict(group="H11_accuracy", role="hypothesis", pct=a["point"], lo=a["lo"], hi=a["hi"], verdict=str(a["non_inferior"]), margin=a["tol"]))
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
    ap.add_argument("--plan", default="configs/prereg_v4_plan.yaml")
    ap.add_argument("--shift-rule", choices=("max_abs", "max_gain", "median_abs"), default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="results/processed/prereg_v4.csv")
    args = ap.parse_args()
    res = analyze(args.plan, n_boot=args.n_boot, shift_rule=args.shift_rule)
    print(report(res))
    if args.shift_rule is None:
        write_csv(res, args.out)


if __name__ == "__main__":
    main()
