"""Pre-registered analysis of prereg-v6 (D-039): H16 (CIFAR-10 pixels, MLP) and H17 (CIFAR-10 images, small CNN), deep supervision B against the baseline A
with THREE independent tunings of each arm on the same fresh paired seeds.

  python scripts/analyze_prereg6.py                          # reads configs/prereg_v6_plan.yaml and its out_dir
  python scripts/analyze_prereg6.py --setting G              # one setting only (descriptive until both are done)

Refuses to run if a group lacks any of its seeds or a run did not finish its horizon. The rules are those of src/prereg6.py: (a) pooled gain over the
three tunings per arm, margin 5%, 97.5% intervals; (b) tuning-level guards (median 5% lower, at least 7 of 9 pairs); (c) reach; (d) accuracy. The report
also prints the exact rank p, the hierarchical bootstrap, the 3 x 3 matrix, the spread of the tunings and the replication of the prereg-v5 comparison
(descriptive) and warns when the run headers do not show one clean commit. Writes results/processed/prereg_v6.csv (only for the full analysis).
"""
import argparse
import csv
import glob
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # run from anywhere

from src import prereg6
from src.final import load_plan, plan_meta
from src.sweep import REPO, load_run, score_run


def load_scores(plan_path, repo=REPO, settings=None):
    """Scores of every group of the plan (of the given settings only, e.g. ("G",)): {group: {seed: {target: score dict, "final": acc}}}."""
    groups = [g for g in load_plan(plan_path, repo=repo) if settings is None or prereg6.setting_of(g["name"]) in settings]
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
        targets = prereg6.targets_of(prereg6.setting_of(g["name"]))
        scores[g["name"]] = {}
        for s, rows in runs[g["name"]].items():
            per = {t: score_run(rows, t) for t in targets}
            per["final"] = float(np.mean([r["val_acc"] for r in rows[-prereg6.LATE_K:]]))
            scores[g["name"]][s] = per
    return scores, meta, prov


def analyze(plan_path, repo=REPO, n_boot=10000, settings=None):
    prereg6.check_targets(repo)
    scores, meta, prov = load_scores(plan_path, repo, settings)
    res = prereg6.analyze_all(scores, n_boot=n_boot)
    out = dict(settings=res, provenance={f"{c}|dirty={d}": n for (c, d), n in sorted(prov.items(), key=lambda kv: str(kv[0]))},
               provenance_ok=len(prov) == 1 and all(d is False for (_, d) in prov), complete=set(res) == set(prereg6.SETTINGS))
    return out


def _fmt(c):
    return f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"


def report(out):
    L = [f"prereg-v6 (D-039): margin {prereg6.MARGIN:.0f}%; {100 * (1 - prereg6.ALPHA):.1f}% paired-bootstrap intervals (alpha {prereg6.ALPHA:.3f} = 0.05 / 2); "
         f"tuning level: median of B's three tuning means >= {prereg6.MARGIN:.0f}% below A's and >= {prereg6.PAIRS_MIN} of 9 pairs favour B at both targets; "
         f"reach >= {100 * prereg6.REACH_MIN:.0f}% of B's runs at both targets; accuracy non-inferiority {-prereg6.ACC_TOL_PTS} points"]
    if not out["complete"]:
        L.append("NOTE: only part of the plan was analysed; this is descriptive, the pre-registered analysis needs both settings.")
    if not out["provenance_ok"]:
        L.append("WARNING: run headers do not show one clean commit: " + "; ".join(f"{k} x{c}" for k, c in out["provenance"].items()))
    else:
        L.append("run headers: " + "; ".join(f"{k} x{c}" for k, c in out["provenance"].items()))
    for key, r in out["settings"].items():
        s = prereg6.SETTINGS[key]
        n = len(r["seeds"])
        L.append(f"\n{r['hypothesis']}: {s['label']}; B tunings {', '.join(s['B'])} versus A tunings {', '.join(s['A'])}; {n} paired seeds {r['seeds'][0]} to {r['seeds'][-1]}; "
                 f"targets {tuple(r['targets'])}")
        for t, x in r["pooled"].items():
            L.append(f"  target {t}: pooled change {_fmt((x['point'], x['lo'], x['hi']))} (B cheaper than A in {x['n_better']} of {n} seeds) -> {x['verdict']}")
            L.append(f"     tuning level: median B vs median A {x['median_change']:+.1f}% (ok: {x['median_ok']}); pairs favouring B {x['pairs']:g} of 9 (ok: {x['pairs_ok']}); "
                     f"exact rank p {x['rank_p']:.3f}; hierarchical interval [{x['hier'][0]:+.1f}, {x['hier'][1]:+.1f}]")
            L.append("     tuning means (GFLOPs): A " + ", ".join(f"{m / 1e9:.0f}" for m in x["a_means"]) + "; B " + ", ".join(f"{m / 1e9:.0f}" for m in x["b_means"]))
        a = r["accuracy"]
        L.append(f"  final accuracy B minus A (tuning-averaged): {_fmt((a['point'], a['lo'], a['hi']))} points; non-inferior: {a['non_inferior']}")
        L.append("  share of B's runs reaching the target: " + ", ".join(f"{t}: {100 * v:.0f}%" for t, v in r["reach_share"].items()) + f"; reach condition met: {r['reach_ok']}")
        L.append(f"  tuning-level guards met at both targets: {r['tuning_ok']}")
        L.append(f"  VERDICT {r['hypothesis']}: {r['overall']}")
        L.append("  spread of the tunings (max / min of the mean FLOPs-to-target): " +
                 "; ".join(f"{arm}: " + ", ".join(f"{t}: {v:.3f}" for t, v in sp.items()) for arm, sp in r["spread"].items()))
        for t in r["targets"]:
            L.append(f"  matrix at {t}, change of each B tuning (rows {', '.join(s['B'])}) against each A tuning (columns {', '.join(s['A'])}), %:")
            for b, row in zip(s["B"], r["matrix"][t]):
                L.append(f"     {b}: " + "  ".join(f"{v:+6.1f}" for v in row))
        rp = r["replication"]
        L.append(f"  replication of the prereg-v5 comparison on these seeds ({rp['grp']} against {rp['ref']}): " +
                 "; ".join(f"{t}: {_fmt(c)}" for t, c in rp["change"].items()) + f"; accuracy {_fmt(rp['acc'])} points")
        L.append("  descriptive per tuning (mean GFLOPs at each target, reached, final accuracy)")
        for g, d in r["descriptive"].items():
            cells = "; ".join(f"{t}: {d[t]['mean_gflops']:7.1f} ({d[t]['n_reached']:>2}/{n})" for t in r["targets"])
            L.append(f"    {g:>5}: {cells}; acc {d['final_acc']:.4f}")
    return "\n".join(L)


def write_csv(out, path):
    rows = []
    for key, r in out["settings"].items():
        for g, d in r["descriptive"].items():
            for t in r["targets"]:
                rows.append(dict(setting=key, group=g, target=t, mean_gflops=d[t]["mean_gflops"], n_reached=d[t]["n_reached"], final_acc=d["final_acc"]))
        for t, x in r["pooled"].items():
            rows.append(dict(setting=key, group=r["hypothesis"], target=t, pct=x["point"], lo=x["lo"], hi=x["hi"], verdict=x["verdict"], margin=r["margin"],
                             n_better=x["n_better"], median_change=x["median_change"], pairs=x["pairs"], rank_p=x["rank_p"],
                             hier_lo=x["hier"][0], hier_hi=x["hier"][1], overall=r["overall"], tuning_ok=r["tuning_ok"], reach_ok=r["reach_ok"]))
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
    ap.add_argument("--plan", default="configs/prereg_v6_plan.yaml")
    ap.add_argument("--setting", choices=sorted(prereg6.SETTINGS), nargs="+", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="results/processed/prereg_v6.csv")
    args = ap.parse_args()
    out = analyze(args.plan, n_boot=args.n_boot, settings=args.setting)
    print(report(out))
    if out["complete"]:
        write_csv(out, args.out)


if __name__ == "__main__":
    main()
