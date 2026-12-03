"""prereg-v5 (decision D-038): the pre-registered analysis of H14 and H15, the confirmation of deep supervision (arm B, auxiliary loss on the middle
state) on CIFAR-10 against the better of the two tunings of the baseline (A2).

H14: on CIFAR-10 flattened pixels (the 4-layer MLP, tuning tags t22 for B and t23 for A2), B against A2.
H15: on CIFAR-10 images with the small plain CNN (tuning tags t24 for B and t25 for A2), B against A2.
Both use the rule of D-019 (paired percentage change of the mean FLOPs-to-target, percentile interval, both targets of the dataset must agree; a
target not reached is charged the whole run) with a margin of 5% and NO re-tuning shift (the reference already is the better of two tunings of A;
a third tuning of A is not part of this plan, and A, the first tuning, is descriptive). A positive verdict also needs the reach condition (B reaches
both targets in at least 80% of the seeds) and the accuracy non-inferiority (the lower end of the paired interval of B's final accuracy minus A2's is
above -0.3 points). Two confirmatory comparisons share the error budget of 0.05, so ALPHA = 0.05 / 2 and the intervals are 97.5% intervals. The
settings are analysed separately (they have different seeds and targets); there is no pooled verdict. Everything under `descriptive` decides nothing.
"""
import numpy as np

from src.sweep import REPO, margin_verdict, overall_verdict, paired_pct_change

FAMILY_ALPHA, N_HYPOTHESES = 0.05, 2
ALPHA = FAMILY_ALPHA / N_HYPOTHESES                  # per comparison; 97.5% two-sided percentile intervals
MARGIN = 5.0                                         # percent; both hypotheses
REACH_MIN = 0.8                                      # share of seeds that must reach both targets for a positive verdict
ACC_TOL_PTS = 0.3                                    # non-inferiority margin on the final accuracy, in points
LATE_K = 5                                           # final accuracy = mean of the last LATE_K evaluations
# setting key -> hypothesis, dataset, the targets it was written for (configs/datasets/<dataset>_targets.json), the groups, the seeds
SETTINGS = {
    "G": dict(hyp="H14", dataset="cifar10", targets=(0.53, 0.535), reference="G_A2", primary="G_B", descriptive=("G_A",), seeds="3300-3319",
              label="CIFAR-10 pixels, 4-layer MLP"),
    "C": dict(hyp="H15", dataset="cifar10cnn", targets=(0.63, 0.635), reference="C_A2", primary="C_B", descriptive=("C_A",), seeds="3400-3419",
              label="CIFAR-10 images, small CNN"),
}
GROUP_CONFIGS = {                                    # group -> tuned config (the plan names exactly these files)
    "G_A2": "configs/tuned/t23_g_base_two.yaml", "G_B": "configs/tuned/t22_g_deepsup_two.yaml", "G_A": "configs/tuned/t22_g_base_two.yaml",
    "C_A2": "configs/tuned/t25_c_base_two.yaml", "C_B": "configs/tuned/t24_c_deepsup_two.yaml", "C_A": "configs/tuned/t24_c_base_two.yaml",
}
ROLE_OF = {"reference": "reference", "primary": "primary", "descriptive": "descriptive"}


def setting_of(group):
    """'G' or 'C' for a group name such as G_B."""
    key = group.split("_")[0]
    if key not in SETTINGS:
        raise ValueError(f"group {group!r} does not belong to a setting of prereg-v5 ({sorted(SETTINGS)})")
    return key


def targets_of(key):
    return SETTINGS[key]["targets"]


def check_targets(repo=REPO):
    from src.datasets import dataset_targets
    for key, s in SETTINGS.items():
        got = dataset_targets(s["dataset"], repo)
        if tuple(got) != tuple(s["targets"]):
            raise ValueError(f"the targets of {s['dataset']} are {got}, prereg-v5 was written for {s['targets']}")


def expected_roles():
    out = {}
    for s in SETTINGS.values():
        out[s["reference"]], out[s["primary"]] = "reference", "primary"
        out.update({g: "descriptive" for g in s["descriptive"]})
    return out


# ----------------------------------------------------------------------------- the analysis
def _arr(scores, name, seeds, target):
    return np.array([scores[name][s][target]["score"] for s in seeds], dtype=float)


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


def analyze_setting(scores, key, n_boot=10000, boot_seed=0):
    """scores: {group: {seed: {target: score dict, "final": accuracy}}} for the groups of ONE setting. Returns the verdict of its hypothesis, the
    accuracy comparison, the noise floor between the two tunings of A and the descriptive group."""
    s = SETTINGS[key]
    targets = s["targets"]
    need = [s["reference"], s["primary"], *s["descriptive"]]
    missing = [g for g in need if g not in scores]
    if missing:
        raise ValueError(f"setting {key}: groups {missing} are missing")
    seed_sets = {g: sorted(scores[g]) for g in need}
    seeds = seed_sets[s["reference"]]
    if any(v != seeds for v in seed_sets.values()):
        raise ValueError(f"setting {key}: all groups must have the same seeds (paired); got { {g: (v[0], v[-1], len(v)) for g, v in seed_sets.items()} }")
    n = len(seeds)
    ref, prim = s["reference"], s["primary"]
    f = {g: {t: _arr(scores, g, seeds, t) for t in targets} for g in need}
    reached = {g: {t: _reached(scores, g, seeds, t) for t in targets} for g in need}
    per, verdicts = {}, []
    for t in targets:
        p, lo, hi = _change(f[ref][t], f[prim][t], n_boot, boot_seed)
        v = margin_verdict(p, lo, hi, MARGIN, None)
        per[t] = dict(point=p, lo=lo, hi=hi, verdict=v, n_better=int(np.sum(f[prim][t] < f[ref][t])), n_seeds=n, reached=reached[prim][t],
                      reached_ref=reached[ref][t])
        verdicts.append(v)
    overall = overall_verdict(verdicts)
    reach_ok = all(reached[prim][t] >= REACH_MIN * n for t in targets)
    a = acc_diff(_final(scores, ref, seeds), _final(scores, prim, seeds), n_boot, seed=boot_seed)
    acc = dict(point=a[0], lo=a[1], hi=a[2], tol=-ACC_TOL_PTS, non_inferior=bool(a[1] > -ACC_TOL_PTS))
    if overall == "supported" and not (reach_ok and acc["non_inferior"]):
        overall = "inconclusive"                      # a gain bought with seeds that miss the targets, or with accuracy, is not the claim
    desc = {}
    for g in need:
        d = dict(final_acc=float(_final(scores, g, seeds).mean()))
        if g != ref:
            d["acc_vs_ref"] = acc_diff(_final(scores, ref, seeds), _final(scores, g, seeds), n_boot, seed=boot_seed)
        for t in targets:
            row = dict(mean_gflops=float(f[g][t].mean() / 1e9), n_reached=reached[g][t])
            if g != ref:
                row["vs_ref"] = _change(f[ref][t], f[g][t], n_boot, boot_seed)
            if g != prim:
                row["vs_primary"] = _change(f[prim][t], f[g][t], n_boot, boot_seed)
            d[t] = row
        desc[g] = d
    noise = {t: float(max(f[g][t].mean() for g in (ref, *s["descriptive"])) / min(f[g][t].mean() for g in (ref, *s["descriptive"]))) for t in targets}
    return dict(setting=key, hypothesis=s["hyp"], seeds=list(seeds), targets=list(targets), margin=MARGIN, alpha=ALPHA, per_target=per,
                overall=overall, reach_ok=reach_ok, accuracy=acc, noise_floor=noise, descriptive=desc, reached=reached)


def analyze_all(scores, n_boot=10000, boot_seed=0):
    """scores: {group: {seed: ...}} for all six groups. One result per setting."""
    by_setting = {}
    for g in scores:
        by_setting.setdefault(setting_of(g), {})[g] = scores[g]
    return {k: analyze_setting(by_setting[k], k, n_boot, boot_seed) for k in SETTINGS if k in by_setting}
