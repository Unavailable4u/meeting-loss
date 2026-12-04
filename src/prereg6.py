"""prereg-v6 (decision D-039): the pre-registered analysis of H16 and H17, the symmetric re-tuning test of deep supervision (arm B) against the baseline
(arm A) on CIFAR-10: THREE independent tunings of each arm, every tuning run on the same fresh paired seeds, so that the gain of B can be told from
the luck of one tuning.

H16: CIFAR-10 flattened pixels, 4-layer MLP: A tunings t22, t23, t28; B tunings t22, t26, t27.
H17: CIFAR-10 images, small plain CNN: A tunings t24, t25, t31; B tunings t24, t29, t30.

Rule (per setting; the settings are analysed separately; the targets are those of prereg-v5):
 (a) pooled gain: per seed, the mean FLOPs-to-target over the three tunings of an arm (a missed target charged the whole run); paired percentage
     change of B against A over the seeds, 97.5% percentile interval (two comparisons share 0.05); margin_verdict of D-019 with margin 5% and no shift,
     both targets must agree. This treats the six tunings as given: it carries the seed noise only.
 (b) tuning level (guards against tuning luck; with 3 v 3 the smallest possible exact p of a rank test is 0.05, so these are consistency guards, not a
     significance test): at both targets the median over B's three tuning means is at least 5% below the median over A's three, and in at least 7 of
     the 9 pairs (B tuning, A tuning) the B tuning's mean is lower.
 (c) reach: at least 80% of the 60 runs of B reach both targets.
 (d) accuracy: the final accuracy (mean of the last 5 evaluations, averaged over the three tunings per seed) of B minus A has a paired interval whose
     lower end is above -0.3 points.
 SUPPORTED if (a) supported at both targets and (b), (c), (d) hold; REFUTED if (a) is refuted at both targets (the interval excludes a gain of 5%);
 otherwise INCONCLUSIVE. Reported, never decisive: the exact permutation p of the tuning-level rank statistic, a hierarchical bootstrap that also
 resamples the tunings, the matrix of the nine pairs, the spread of the tunings within each arm, and the replication of the prereg-v5 comparison
 (the first tuning of B against the second tuning of A) on these fresh seeds.
"""
import itertools

import numpy as np

from src.sweep import REPO, margin_verdict, overall_verdict, paired_pct_change

FAMILY_ALPHA, N_HYPOTHESES = 0.05, 2
ALPHA = FAMILY_ALPHA / N_HYPOTHESES
MARGIN = 5.0                                         # percent
REACH_MIN = 0.8                                      # share of B's runs (tunings x seeds) that must reach both targets
ACC_TOL_PTS = 0.3
PAIRS_MIN = 7                                        # of 9 (B tuning, A tuning) pairs must favour B at both targets
LATE_K = 5
SETTINGS = {
    "G": dict(hyp="H16", dataset="cifar10", targets=(0.53, 0.535), seeds="3500-3519", label="CIFAR-10 pixels, 4-layer MLP",
              A=("G_A1", "G_A2", "G_A3"), B=("G_B1", "G_B2", "G_B3")),
    "C": dict(hyp="H17", dataset="cifar10cnn", targets=(0.63, 0.635), seeds="3600-3619", label="CIFAR-10 images, small CNN",
              A=("C_A1", "C_A2", "C_A3"), B=("C_B1", "C_B2", "C_B3")),
}
GROUP_CONFIGS = {
    "G_A1": "configs/tuned/t22_g_base_two.yaml", "G_A2": "configs/tuned/t23_g_base_two.yaml", "G_A3": "configs/tuned/t28_g_base_two.yaml",
    "G_B1": "configs/tuned/t22_g_deepsup_two.yaml", "G_B2": "configs/tuned/t26_g_deepsup_two.yaml", "G_B3": "configs/tuned/t27_g_deepsup_two.yaml",
    "C_A1": "configs/tuned/t24_c_base_two.yaml", "C_A2": "configs/tuned/t25_c_base_two.yaml", "C_A3": "configs/tuned/t31_c_base_two.yaml",
    "C_B1": "configs/tuned/t24_c_deepsup_two.yaml", "C_B2": "configs/tuned/t29_c_deepsup_two.yaml", "C_B3": "configs/tuned/t30_c_deepsup_two.yaml",
}
NEW_TUNINGS = {   # tag -> (sweep arm, selection seeds); trials depend on (tag, arm) only, so every tag is an independent tuning
    "t26": ("g_deepsup", (26000, 26001)), "t27": ("g_deepsup", (27000, 27001)), "t28": ("g_base", (28000, 28001)),
    "t29": ("c_deepsup", (29000, 29001)), "t30": ("c_deepsup", (30000, 30001)), "t31": ("c_base", (31000, 31001)),
}


def setting_of(group):
    key = group.split("_")[0]
    if key not in SETTINGS:
        raise ValueError(f"group {group!r} does not belong to a setting of prereg-v6 ({sorted(SETTINGS)})")
    return key


def targets_of(key):
    return SETTINGS[key]["targets"]


def check_targets(repo=REPO):
    from src.datasets import dataset_targets
    for s in SETTINGS.values():
        got = dataset_targets(s["dataset"], repo)
        if tuple(got) != tuple(s["targets"]):
            raise ValueError(f"the targets of {s['dataset']} are {got}, prereg-v6 was written for {s['targets']}")


def expected_roles():
    out = {}
    for s in SETTINGS.values():
        out.update({g: "reference" for g in s["A"]})
        out.update({g: "primary" for g in s["B"]})
    return out


# ----------------------------------------------------------------------------- the analysis
def _arr(scores, name, seeds, target):
    return np.array([scores[name][s][target]["score"] for s in seeds], dtype=float)


def _final(scores, name, seeds):
    return np.array([scores[name][s]["final"] for s in seeds], dtype=float)


def _reached(scores, name, seeds, target):
    return int(sum(bool(scores[name][s][target]["reached"]) for s in seeds))


def acc_diff(ref, grp, n_boot=10000, alpha=ALPHA, seed=0):
    """Paired bootstrap over seeds of mean(grp) - mean(ref) in accuracy points: (point, lo, hi)."""
    ref, grp = np.asarray(ref, float), np.asarray(grp, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ref), size=(n_boot, len(ref)))
    stat = 100.0 * (grp[idx].mean(axis=1) - ref[idx].mean(axis=1))
    return float(100.0 * (grp.mean() - ref.mean())), float(np.quantile(stat, alpha / 2)), float(np.quantile(stat, 1 - alpha / 2))


def pair_count(b_means, a_means):
    """Number of pairs (B tuning, A tuning) in which the B tuning's mean is lower (ties count half)."""
    return float(sum(1.0 if b < a else 0.5 if b == a else 0.0 for b in b_means for a in a_means))


def exact_rank_p(b_means, a_means):
    """One-sided exact permutation p of the pair count: the share of the ways to label the pooled tunings as B that give at least as many pairs
    favouring B (with 3 v 3 the smallest value is 1 / 20 = 0.05)."""
    pool = list(b_means) + list(a_means)
    nb, obs = len(b_means), pair_count(b_means, a_means)
    hits = total = 0
    for idx in itertools.combinations(range(len(pool)), nb):
        b = [pool[i] for i in idx]
        a = [pool[i] for i in range(len(pool)) if i not in idx]
        total += 1
        hits += pair_count(b, a) >= obs - 1e-12
    return hits / total


def hier_bootstrap(fa, fb, n_boot=10000, alpha=ALPHA, seed=0):
    """Percentile interval of the pooled percentage change when the seeds AND the tunings of each arm are resampled with replacement.
    fa, fb: arrays (n_tunings, n_seeds)."""
    rng = np.random.default_rng(seed)
    ka, kb, n = len(fa), len(fb), fa.shape[1]
    out = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        a = fa[rng.integers(0, ka, ka)][:, s].mean(axis=0)
        b = fb[rng.integers(0, kb, kb)][:, s].mean(axis=0)
        out[i] = 100.0 * (b.mean() / a.mean() - 1.0)
    return float(np.quantile(out, alpha / 2)), float(np.quantile(out, 1 - alpha / 2))


def analyze_setting(scores, key, n_boot=10000, boot_seed=0):
    s = SETTINGS[key]
    targets, A, B = s["targets"], list(s["A"]), list(s["B"])
    missing = [g for g in A + B if g not in scores]
    if missing:
        raise ValueError(f"setting {key}: groups {missing} are missing")
    seed_sets = {g: sorted(scores[g]) for g in A + B}
    seeds = seed_sets[A[0]]
    if any(v != seeds for v in seed_sets.values()):
        raise ValueError(f"setting {key}: all groups must have the same seeds (paired); got { {g: (v[0], v[-1], len(v)) for g, v in seed_sets.items()} }")
    n = len(seeds)
    f = {g: {t: _arr(scores, g, seeds, t) for t in targets} for g in A + B}
    reached = {g: {t: _reached(scores, g, seeds, t) for t in targets} for g in A + B}
    pooled, per, verdicts = {}, {}, []
    for t in targets:
        pa = np.mean([f[g][t] for g in A], axis=0)
        pb = np.mean([f[g][t] for g in B], axis=0)
        p, lo, hi = paired_pct_change(pa, pb, n_boot=n_boot, alpha=ALPHA, seed=boot_seed)
        v = margin_verdict(p, lo, hi, MARGIN, None)
        a_means = [float(f[g][t].mean()) for g in A]
        b_means = [float(f[g][t].mean()) for g in B]
        med = 100.0 * (np.median(b_means) / np.median(a_means) - 1.0)
        pairs = pair_count(b_means, a_means)
        h_lo, h_hi = hier_bootstrap(np.array([f[g][t] for g in A]), np.array([f[g][t] for g in B]), n_boot=min(n_boot, 5000), seed=boot_seed)
        per[t] = dict(point=p, lo=lo, hi=hi, verdict=v, n_better=int(np.sum(pb < pa)), n_seeds=n, median_change=float(med), pairs=pairs,
                      median_ok=bool(med <= -MARGIN), pairs_ok=bool(pairs >= PAIRS_MIN), rank_p=exact_rank_p(b_means, a_means),
                      hier=(h_lo, h_hi), a_means=a_means, b_means=b_means)
        verdicts.append(v)
    overall = overall_verdict(verdicts)
    n_b_runs = n * len(B)
    reach_share = {t: sum(reached[g][t] for g in B) / n_b_runs for t in targets}
    reach_ok = all(sh >= REACH_MIN for sh in reach_share.values())
    fa = np.mean([_final(scores, g, seeds) for g in A], axis=0)
    fb = np.mean([_final(scores, g, seeds) for g in B], axis=0)
    a = acc_diff(fa, fb, n_boot, seed=boot_seed)
    acc = dict(point=a[0], lo=a[1], hi=a[2], tol=-ACC_TOL_PTS, non_inferior=bool(a[1] > -ACC_TOL_PTS))
    tuning_ok = all(r["median_ok"] and r["pairs_ok"] for r in per.values())
    if overall == "supported" and not (tuning_ok and reach_ok and acc["non_inferior"]):
        overall = "inconclusive"
    desc = {}
    for g in A + B:
        d = dict(final_acc=float(_final(scores, g, seeds).mean()))
        for t in targets:
            d[t] = dict(mean_gflops=float(f[g][t].mean() / 1e9), n_reached=reached[g][t])
        desc[g] = d
    matrix = {t: [[100.0 * (float(f[b][t].mean()) / float(f[a][t].mean()) - 1.0) for a in A] for b in B] for t in targets}
    spread = {arm: {t: float(max(f[g][t].mean() for g in gs) / min(f[g][t].mean() for g in gs)) for t in targets} for arm, gs in (("A", A), ("B", B))}
    rep_ref, rep_grp = A[1], B[0]                      # the prereg-v5 comparison: B at its first tuning against A at its second
    repl = {}
    for t in targets:
        repl[t] = paired_pct_change(f[rep_ref][t], f[rep_grp][t], n_boot=n_boot, alpha=ALPHA, seed=boot_seed)
    ra = acc_diff(_final(scores, rep_ref, seeds), _final(scores, rep_grp, seeds), n_boot, seed=boot_seed)
    return dict(setting=key, hypothesis=s["hyp"], seeds=list(seeds), targets=list(targets), margin=MARGIN, alpha=ALPHA, pooled=per, overall=overall,
                tuning_ok=tuning_ok, reach_ok=reach_ok, reach_share=reach_share, accuracy=acc, descriptive=desc, matrix=matrix, spread=spread,
                replication=dict(ref=rep_ref, grp=rep_grp, change=repl, acc=ra), reached=reached)


def analyze_all(scores, n_boot=10000, boot_seed=0):
    by_setting = {}
    for g in scores:
        by_setting.setdefault(setting_of(g), {})[g] = scores[g]
    return {k: analyze_setting(by_setting[k], k, n_boot, boot_seed) for k in SETTINGS if k in by_setting}
