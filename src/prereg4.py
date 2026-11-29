"""prereg-v4 (decision D-034): the derived configs and the pre-registered analysis of H11, H12 and H13, the confirmation of the selective backward
pass at kept fraction 0.3 without a warm-up (S30) on Fashion-MNIST.

H11 (primary): S30 against A (arm A tuned on Fashion-MNIST, tag t17), margin 15%, with the re-tuning shift of A (rule `max_gain`, the further tuning
  A2 of tag t18), PLUS two conditions that belong to the hypothesis: S30 reaches BOTH targets in at least 80% of the seeds (the repair of E-037),
  and the final accuracy of S30 is not more than 0.3 points below A's (non-inferiority: the lower end of the paired interval of S30 minus A,
  in points, is above -0.3).
H12: S30 against the tuned shallow network S (tag t17, arm `shallow`), margin 10%, no shift.
H13: S30 against Selective-Backprop SBT (tag t17), margin 15%, uncached count (the released algorithm), no shift.
All three use the rule of D-019 (paired percentage change of the mean FLOPs-to-target, percentile interval, both targets 0.885 and 0.89 must
agree; a target not reached is charged the whole run). Three confirmatory comparisons share the error budget of 0.05, so ALPHA = 0.05 / 3 and the
intervals are 98.33% intervals (as in prereg-v3). For H12 and H13 a positive verdict needs the same reach condition as H11. The noise floor and
everything under `descriptive` decide nothing.
"""
import copy

import numpy as np
import yaml

from src.sweep import REPO, margin_verdict, overall_verdict, paired_pct_change, shift_value

TARGETS = (0.885, 0.89)                              # configs/datasets/fmnist_targets.json (E-036); checked by `check_targets`
FAMILY_ALPHA, N_HYPOTHESES = 0.05, 3
ALPHA = FAMILY_ALPHA / N_HYPOTHESES                  # per comparison; 98.33% two-sided percentile intervals
MARGINS = {"H11": 15.0, "H12": 10.0, "H13": 15.0}
PRIMARY = "S30"
REFERENCES = {"H11": "A", "H12": "S", "H13": "SBT"}
REACH_MIN = 0.8                                      # share of seeds that must reach both targets for a positive verdict
ACC_TOL_PTS = 0.3                                    # non-inferiority margin on the final accuracy, in points (H11)
LATE_K = 5                                           # final accuracy = mean of the last LATE_K evaluations
A_CONFIG = "configs/tuned/t17_f_base_two.yaml"
DERIVED = {                                          # name -> (sel_frac, sel_warmup, sel_mode)
    "S30": (0.3, 0, "top"),
    "S50": (0.5, 0, "top"),
    "S20": (0.2, 0, "top"),
}


def check_targets(repo=REPO):
    from src.datasets import dataset_targets
    got = dataset_targets("fmnist", repo)
    if tuple(got) != TARGETS:
        raise ValueError(f"the targets of Fashion-MNIST are {got}, prereg-v4 was written for {TARGETS}")


def derive_config(name, repo=REPO):
    """A's tuned config (t17, Fashion-MNIST) with only the selective-backward keys and the stage changed."""
    if name not in DERIVED:
        raise ValueError(f"unknown derived config {name!r}; choose from {sorted(DERIVED)}")
    frac, warm, mode = DERIVED[name]
    cfg = copy.deepcopy(yaml.safe_load(open(repo / A_CONFIG)))
    if cfg.get("dataset") != "fmnist":
        raise ValueError(f"{A_CONFIG} is not a Fashion-MNIST config")
    cfg.update(stage=f"prereg4-{name}", arm="selective", sel_frac=frac, sel_warmup=warm, sel_mode=mode)
    return cfg


# ----------------------------------------------------------------------------- the analysis
def _by_role(roles, role, exactly_one=False):
    names = [n for n, r in roles.items() if r == role]
    if exactly_one and len(names) != 1:
        raise ValueError(f"the plan needs exactly one group with role {role!r}, found {names}")
    return names[0] if exactly_one else names


def _check_paired(scores):
    seeds = {n: sorted(g) for n, g in scores.items()}
    first = next(iter(seeds.values()))
    if any(s != first for s in seeds.values()):
        raise ValueError(f"all groups must have the same seeds (paired); got { {n: (s[0], s[-1], len(s)) for n, s in seeds.items()} }")
    return first


def _arr(scores, name, seeds, target, key="score"):
    vals = [scores[name][s][target].get(key) for s in seeds]
    if any(v is None for v in vals):
        return None
    return np.array(vals, dtype=float)


def _final(scores, name, seeds):
    return np.array([scores[name][s]["final"] for s in seeds], dtype=float)


def _reached(scores, name, seeds, target):
    return int(sum(bool(scores[name][s][target]["reached"]) for s in seeds))


def _change(ref, grp, n_boot, seed):
    return paired_pct_change(ref, grp, n_boot=n_boot, alpha=ALPHA, seed=seed)


def acc_diff(ref, grp, n_boot=10000, alpha=ALPHA, seed=0):
    """Paired bootstrap over seeds of mean(grp) - mean(ref) in accuracy points: (point, lo, hi)."""
    ref, grp = np.asarray(ref, float), np.asarray(grp, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ref), size=(n_boot, len(ref)))
    stat = 100.0 * (grp[idx].mean(axis=1) - ref[idx].mean(axis=1))
    return float(100.0 * (grp.mean() - ref.mean())), float(np.quantile(stat, alpha / 2)), float(np.quantile(stat, 1 - alpha / 2))


def _verdict_rows(ref, grp, margin, shifts, reached, n, n_boot, seed):
    rows, verdicts = {}, []
    for t in TARGETS:
        p, lo, hi = _change(ref[t], grp[t], n_boot, seed)
        v = margin_verdict(p, lo, hi, margin, None if shifts is None else shifts[t])
        rows[t] = dict(point=p, lo=lo, hi=hi, verdict=v, shift=None if shifts is None else shifts[t],
                       n_better=int(np.sum(grp[t] < ref[t])), n_seeds=int(len(grp[t])), reached=reached[t])
        verdicts.append(v)
    overall = overall_verdict(verdicts)
    reach_ok = all(reached[t] >= REACH_MIN * n for t in TARGETS)
    if overall == "supported" and not reach_ok:
        overall = "inconclusive"                      # a gain on FLOPs bought with seeds that miss the targets is not a gain
    return dict(per_target=rows, overall=overall, margin=margin, reach_ok=reach_ok)


def h11_h13(scores, roles, shift_rule, n_boot=10000, boot_seed=0):
    """scores: {group: {seed: {target: score dict, "final": accuracy}}}; roles: {group: role}. Returns the verdicts of H11, H12 and H13, the shift
    per target, the accuracy comparison, the noise floor and the descriptive comparisons of every group."""
    ref = _by_role(roles, "reference", True)
    prim = _by_role(roles, "primary", True)
    if ref != REFERENCES["H11"] or prim != PRIMARY:
        raise ValueError(f"the plan's reference must be {REFERENCES['H11']!r} and its primary group {PRIMARY!r}; got {ref!r} and {prim!r}")
    for h in ("H12", "H13"):
        if REFERENCES[h] not in scores or roles.get(REFERENCES[h]) != "control":
            raise ValueError(f"{h} needs the group {REFERENCES[h]!r} with role 'control'")
    shift_groups = _by_role(roles, "shift")
    seeds = _check_paired(scores)
    n = len(seeds)
    f = {g: {t: _arr(scores, g, seeds, t) for t in TARGETS} for g in scores}
    reached = {g: {t: _reached(scores, g, seeds, t) for t in TARGETS} for g in scores}
    res = dict(seeds=list(seeds), shift_rule=shift_rule, alpha=ALPHA, groups={g: roles[g] for g in scores}, reached=reached)
    changes = {t: [_change(f[ref][t], f[g][t], n_boot, boot_seed)[0] for g in shift_groups] for t in TARGETS}
    shift = {t: (shift_value(changes[t], shift_rule) if shift_groups else None) for t in TARGETS}
    res["shift"], res["shift_changes"] = shift, {t: dict(zip(shift_groups, changes[t])) for t in TARGETS}
    res["H11"] = _verdict_rows(f[ref], f[prim], MARGINS["H11"], shift if shift_groups else None, reached[prim], n, n_boot, boot_seed)
    acc = acc_diff(_final(scores, ref, seeds), _final(scores, prim, seeds), n_boot, seed=boot_seed)
    res["H11"]["accuracy"] = dict(point=acc[0], lo=acc[1], hi=acc[2], tol=-ACC_TOL_PTS, non_inferior=bool(acc[1] > -ACC_TOL_PTS))
    if res["H11"]["overall"] == "supported" and not res["H11"]["accuracy"]["non_inferior"]:
        res["H11"]["overall"] = "inconclusive"        # cheaper but measurably less accurate: not the claim
    res["H12"] = _verdict_rows(f[REFERENCES["H12"]], f[prim], MARGINS["H12"], None, reached[prim], n, n_boot, boot_seed)
    res["H13"] = _verdict_rows(f[REFERENCES["H13"]], f[prim], MARGINS["H13"], None, reached[prim], n, n_boot, boot_seed)
    tunings = [ref] + shift_groups
    res["noise_floor"] = {t: float(max(f[g][t].mean() for g in tunings) / min(f[g][t].mean() for g in tunings)) for t in TARGETS}
    res["descriptive"] = _descriptive(scores, f, reached, seeds, ref, n_boot, boot_seed)
    return res


def _descriptive(scores, f, reached, seeds, ref, n_boot, boot_seed):
    desc = {}
    for g in scores:
        d = dict(final_acc=float(_final(scores, g, seeds).mean()))
        if g != ref:
            d["acc_vs_A"] = acc_diff(_final(scores, ref, seeds), _final(scores, g, seeds), n_boot, seed=boot_seed)
        for t in TARGETS:
            row = dict(mean_gflops=float(f[g][t].mean() / 1e9), n_reached=reached[g][t])
            if g != ref:
                row["vs_A"] = _change(f[ref][t], f[g][t], n_boot, boot_seed)
            if g != PRIMARY:
                row["vs_S30"] = _change(f[PRIMARY][t], f[g][t], n_boot, boot_seed)
            d[t] = row
        desc[g] = d
    return desc
