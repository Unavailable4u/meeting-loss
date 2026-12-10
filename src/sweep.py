"""Random-search tuning and analysis helpers (decisions D-014, D-017 and D-018).

Everything that is not command-line plumbing lives here so that it can be unit-tested:
the search spaces, the trial sampler, the job runner, the selection rule, and the bootstrap
statistics. The command-line entry points are scripts/run_sweep.py and scripts/analyze.py.

Selection rule (D-017, with the crossing definition of D-018): a trial's score is the mean over its
selection seeds of the FLOPs needed to reach SELECTION_TARGET validation accuracy, where "reach" is
defined in src/crossing.py (default: two consecutive evaluations at or above the target). A run that
never reaches the target is scored with its full budget (the FLOPs of the whole run, so an arm's
extra cost is counted). Lower is better. Ties are broken by the higher mean validation accuracy over
the last LATE_K evaluations, then by the lower trial index. Scores are computed from the saved
curves at analysis time, so the crossing rule can be changed without rerunning anything.
"""
import datetime
import hashlib
import json
import math
import os
import pathlib
import random
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import yaml

from src.crossing import CROSSINGS, DEFAULT_CROSSING, crossing_index

REPO =pathlib.Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "configs" / "template_all_options.yaml"
SWEEP_ROOT = pathlib.Path("results/raw/sweeps")

# --- protocol constants (D-014, D-017) -------------------------------------------------------
SELECTION_TARGET = 0.975        # D-017: FLOPs-to-0.975 is the selection score
N_TRIALS = 25                   # D-014: trials per arm
SWEEP_STEPS = 3000              # D-017: sweeps are limited to 3,000 steps
N_SELECTION_SEEDS = 2           # D-014: 2 seeds per trial
DEFAULT_SEEDS = (1000, 1001)    # first tuning pass; use e.g. 2000 2001 for the re-tuning pass
MIN_SELECTION_SEED = 100        # seeds below this are reserved: 0-9 final runs, E-001, diagnostics
LATE_K = 5                      # tie-break: mean val_acc over the last LATE_K evaluations
AUX_GAMMA_SMALL = 0.05          # PLACEHOLDER for D-014's "small" aux_gamma; confirm before the lock

# --- search spaces (D-014). ("log", lo, hi) | ("uniform", lo, hi) | ("choice", [...]) ---------
COMMON = {
    "lr": ("log", 1e-4, 1e-2),
    "wd": ("log", 1e-6, 1e-2),
    "act": ("choice", ["relu", "tanh"]),
    "lr_schedule": ("choice", ["constant", "cosine"]),
}
_MEET = {
    "lam_meet": ("log", 1e-3, 10.0),
    "lam_inv": ("log", 0.1, 10.0),
    "warmup_steps": ("choice", [200, 500, 1000]),
}
_MEET_NO_INV = {k: v for k, v in _MEET.items() if k != "lam_inv"}      # frozen G, exact-gradient F
_AUX = {
    "lam_aux": ("log", 1e-2, 1.0),
    "aux_gamma": ("choice", [0.0, AUX_GAMMA_SMALL]),
}

# sweep arm -> (config `arm`, fixed config overrides, extra search dimensions)
SWEEP_ARMS = {
    "base":         ("base", {}, {}),                                                  # A
    "deepsup":      ("deepsup", {"aux_sched": "linear"}, _AUX),                        # B-paper
    "deepsup_code": ("deepsup", {"aux_sched": "const", "aux_lr_decay": "power_inv"}, _AUX),  # B-code
    "ae":           ("ae", {}, {"lam_aux": _AUX["lam_aux"]}),                          # C
    "meet":         ("meet", {}, _MEET),                                               # D
    "base_lowlr":   ("base", {}, {"low_lr_mult": ("log", 0.5, 8.0)}),                  # E
    "meet_grad":    ("meet_grad", {}, _MEET_NO_INV),                                   # F (eta_hat fixed)
    "meet_noise":   ("meet", {}, {**_MEET, "sigma_inv": ("log", 0.01, 0.3)}),          # V1
    "meet_ao":      ("meet_ao", {}, _MEET),                                            # V2
    "meet_frozen":  ("meet_frozen", {}, _MEET_NO_INV),                                 # V3
}
MAIN_ARMS = ("base", "deepsup", "ae", "meet", "base_lowlr", "meet_grad")   # A to F

# prereg-v2 (D-023, DR-011). t9: arm A at batch 48 with the horizon of equal samples (3,000 x 128 / 48 = 8,000 steps) and
# evaluations every 125 steps (6,000 samples; arm A evaluates every 6,400; 125 divides 8,000 so that the last evaluation is at the last
# step, which the completeness check of collect_sweep needs: the 133 steps of the small-batch look E-017 would stop at 7,980); the same
# search space as arm A.
# t10: the selective backward pass at sel_frac 0.3 (E-010's S30), the same search space, tuned once as a secondary arm.
SWEEP_ARMS["base_b48"] = ("base", {"batch_size": 48, "eval_every": 125}, {})
SWEEP_ARMS["selective30"] = ("selective", {"sel_frac": 0.3, "sel_warmup": 100, "sel_mode": "top"}, {})
ARM_STEPS = {"base_b48": 8000}  # protocol horizon per sweep arm; every other arm uses SWEEP_STEPS

# Improve track (D-025, DR-016). t11: Selective-Backprop as released (src/sb.py) with beta 2, history 1,024 and one-epoch priming
# fixed and the same four-dimensional search space as arm A (lr, wd, act, lr_schedule), 25 trials, 2 selection seeds; the score is
# the FLOPs to 0.975 as counted for the released algorithm (`flops`: every selection forward pass and the second forward pass
# charged). beta is not searched: it is the method's own knob and E-024 found beta 2 and 3 alike. t12 (optional, descriptive): S
# with kept 0.2 and no warm-up, the same search space, tuned once as S30 was in t10.
SWEEP_ARMS["sb"] = ("sb", {"sb_beta": 2.0, "sb_history": 1024}, {})
SWEEP_ARMS["selective20w0"] = ("selective", {"sel_frac": 0.2, "sel_warmup": 0, "sel_mode": "top"}, {})
SWEEP_ARMS["selective50w0"] = ("selective", {"sel_frac": 0.5, "sel_warmup": 0, "sel_mode": "top"}, {})      # setting study 2 (D-032)
SWEEP_ARMS["selective30w0"] = ("selective", {"sel_frac": 0.3, "sel_warmup": 0, "sel_mode": "top"}, {})      # setting study 3 (D-035)

# Root-cause checks (D-028, DR-019). t13: the baseline tuned IN tanh (activation fixed, lr, wd and schedule searched, 25 trials,
# 2 selection seeds), so that tanh comparisons have a tuned tanh baseline (the G2 check of E-014 used arm A's relu-tuned lr and wd).
# t4: the learned replacement arm of check D (arm meet_replace, `replace_start` 0, `lam_meet` 1.0 fixed; act, lr, wd, schedule and
# lam_inv searched, 25 trials, 2 selection seeds).
SWEEP_ARMS["base_tanh"] = ("base", {"act": "tanh"}, {"act": None})
SWEEP_ARMS["meet_replace"] = ("meet_replace", {"replace_start": 0, "lam_meet": 1.0}, {"lam_inv": _MEET["lam_inv"]})
# Follow-ups (D-029). t14: a second, independent tuning of the baseline in tanh (A2 in tanh; seeds differ from t13's). t15: the learned
# replacement with the radially bounded meeting gradient (`replace_bound` radial), tuned in relu (activation fixed; lr, wd, schedule and
# lam_inv searched, 25 trials, 2 selection seeds): is the relu collapse of check D (E-030) a matter of the unbounded scale of h?
SWEEP_ARMS["meet_replace_rb"] = ("meet_replace", {"replace_start": 0, "lam_meet": 1.0, "replace_bound": "radial", "act": "relu"},
                                 {"lam_inv": _MEET["lam_inv"], "act": None})

# Study 1b, the meeting network (D-030, DR-023, src/meetnet.py). t16: every arm tuned once, 25 trials, 2 selection seeds, 3,000 steps, the
# usual four dimensions (lr, wd, act, lr_schedule) plus the cosine scale `mn_scale` of the meeting loss. The meeting node is written into
# every config (`mn_k`; k = 1 is the equal-cost rule, k = 2 and 3 are the sweep that tests it).
_MN = {"mn_scale": ("log", 3.0, 30.0)}
SWEEP_ARMS["mn_match"] = ("mn_match", {"mn_k": 1}, _MN)                                  # matching only, one-hot code
SWEEP_ARMS["mn_fwd"] = ("mn_fwd", {"mn_k": 1}, _MN)                                      # forward chain continues (readouts fwd and match)
SWEEP_ARMS["mn_noise"] = ("mn_match", {"mn_k": 1, "mn_code": "noise"}, _MN)              # one-hot plus noise vector
SWEEP_ARMS["mn_mh"] = ("mn_match", {"mn_k": 1, "mn_code": "multihot"}, _MN)              # fixed +-1 code (control)
SWEEP_ARMS["mn_table"] = ("mn_table", {"mn_k": 1}, _MN)                                  # ablation: table of free vectors
SWEEP_ARMS["shallow"] = ("shallow", {"mn_k": 1}, {})                                     # baseline: forward chain + linear head, ordinary CE
for _k in (2, 3):
    SWEEP_ARMS[f"mn_match_k{_k}"] = ("mn_match", {"mn_k": _k}, _MN)
    SWEEP_ARMS[f"mn_fwd_k{_k}"] = ("mn_fwd", {"mn_k": _k}, _MN)
MN_SWEEP_ARMS = ("mn_match", "mn_fwd", "mn_noise", "mn_mh", "mn_table", "shallow", "mn_match_k2", "mn_fwd_k2", "mn_match_k3", "mn_fwd_k3")


# Setting study (D-031): the same methods on another dataset. The arms below are the sweep arms above with `dataset: fmnist` added; each is
# tuned on the new dataset with the dataset's own targets (src/datasets.py; `analyze.py select` takes the selection target from the arm's
# dataset). t17: every arm; t18: a second, independent tuning of arm A (the noise reference, as A2 of the MNIST studies).
FMNIST_SWEEP_ARMS = {"f_base": "base", "f_sb": "sb", "f_meet": "meet", "f_deepsup": "deepsup", "f_shallow": "shallow",
                     "f_mn_match": "mn_match", "f_mn_fwd": "mn_fwd", "f_mn_table": "mn_table",
                     "f_mn_match_k2": "mn_match_k2", "f_mn_match_k3": "mn_match_k3", "f_mn_fwd_k3": "mn_fwd_k3"}
# Setting study 2 (D-032): the selective backward pass tuned on Fashion-MNIST at kept fractions 0.2 and 0.5 (tag t19). Kept apart from the
# t17 list above, which names the arms of tag t17.
FMNIST_SELECTIVE_ARMS = {"f_sel20": "selective20w0", "f_sel50": "selective50w0"}
for _new, _old in {**FMNIST_SWEEP_ARMS, **FMNIST_SELECTIVE_ARMS}.items():
    _arm, _fixed, _extra = SWEEP_ARMS[_old]
    SWEEP_ARMS[_new] = (_arm, {**_fixed, "dataset": "fmnist"}, _extra)


# Setting study 3 (D-035): the same methods on CIFAR-10 with flattened pixels (3,072 inputs, the same 4-layer MLP, AdamW). Tag t22: every arm
# below tuned on the dataset (25 trials x 2 selection seeds, 3,000 steps, selection target = the dataset's high target, src/datasets.py);
# t23: a second, independent tuning of arm A (g_base). g_sel30 = the selective backward pass at kept fraction 0.3, no warm-up, tuned.
CIFAR_SWEEP_ARMS = {"g_base": "base", "g_sb": "sb", "g_meet": "meet", "g_deepsup": "deepsup", "g_shallow": "shallow",
                    "g_mn_match": "mn_match", "g_mn_fwd": "mn_fwd", "g_sel30": "selective30w0"}
for _new, _old in CIFAR_SWEEP_ARMS.items():
    _arm, _fixed, _extra = SWEEP_ARMS[_old]
    SWEEP_ARMS[_new] = (_arm, {**_fixed, "dataset": "cifar10"}, _extra)


# Setting study 4 (D-037): the small CNN on CIFAR-10 (dataset name cifar10cnn, src/convnet.py, 8 base channels). Tag t24: arms c_base (A), c_deepsup (B),
# c_meet (D), 25 trials x 2 selection seeds, 3,000 steps, selection target = the high target of the dataset; t25: a second tuning of c_base; c_sel30 (the
# selective backward pass at 0.3, tuned) is defined for a follow-up tag and is not part of t24.
# t32 (D-047): Selective-Backprop tuned on the CNN, beta 2 (as t11, t17, t22) and beta 1 (`sb_beta1`).
SWEEP_ARMS["sb_beta1"] = ("sb", {"sb_beta": 1.0, "sb_history": 1024}, {})
CNN_SWEEP_ARMS = {"c_base": "base", "c_deepsup": "deepsup", "c_meet": "meet", "c_sel30": "selective30w0", "c_sb": "sb", "c_sb1": "sb_beta1"}
for _new, _old in CNN_SWEEP_ARMS.items():
    _arm, _fixed, _extra = SWEEP_ARMS[_old]
    SWEEP_ARMS[_new] = (_arm, {**_fixed, "dataset": "cifar10cnn", "conv_channels": 8}, _extra)


def arm_dataset(arm):
    """Dataset a sweep arm runs on (config key `dataset`, default mnist)."""
    return SWEEP_ARMS[arm][1].get("dataset", "mnist")


def expected_steps(arms):
    """Protocol horizon of a sweep over `arms`. Arms with different horizons need separate tags."""
    steps = {ARM_STEPS.get(a, SWEEP_STEPS) for a in arms}
    if len(steps) != 1:
        raise ValueError(f"arms {list(arms)} have different horizons {sorted(steps)}; use separate tags")
    return steps.pop()


# --- sampling --------------------------------------------------------------------------------
def _rng(tag, arm):
    digest = hashlib.sha1(f"{tag}|{arm}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _draw(rng, spec):
    kind = spec[0]
    if kind == "log":
        v = math.exp(rng.uniform(math.log(spec[1]), math.log(spec[2])))
        return float(f"{v:.6g}")
    if kind == "uniform":
        return float(f"{rng.uniform(spec[1], spec[2]):.6g}")
    if kind == "choice":
        return rng.choice(spec[1])
    raise ValueError(f"unknown search-space kind: {kind}")


def sample_trials(arm, tag, n=N_TRIALS):
    """Deterministic list of n hyperparameter dicts for this arm; depends only on (tag, arm)."""
    if arm not in SWEEP_ARMS:
        raise ValueError(f"unknown sweep arm {arm!r}; choose from {sorted(SWEEP_ARMS)}")
    dims = {k: v for k, v in {**COMMON, **SWEEP_ARMS[arm][2]}.items() if v is not None}   # None removes a common dimension
    rng = _rng(tag, arm)
    return [{k: _draw(rng, spec) for k, spec in dims.items()} for _ in range(n)]


def build_cfg(arm, hp, seed, tag, max_steps=SWEEP_STEPS, template=TEMPLATE):
    """Full run config for one (arm, trial, seed): template defaults + arm settings + trial hp."""
    with open(template) as f:
        cfg = yaml.safe_load(f)
    cfg_arm, fixed, _ = SWEEP_ARMS[arm]
    cfg.update(fixed)
    cfg.update(hp)
    cfg.update(arm=cfg_arm, seed=int(seed), stage=f"sweep{tag}", max_steps=int(max_steps))
    return cfg


# --- jobs ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Job:
    tag: str
    arm: str
    trial: int
    seed: int
    hp: dict = field(compare=False)
    max_steps: int = SWEEP_STEPS
    root: str = str(SWEEP_ROOT)

    @property
    def path(self):
        return pathlib.Path(self.root) / self.tag / f"{self.arm}_t{self.trial:02d}_s{self.seed}.jsonl"


def check_tag(tag):
    if not tag or not tag.replace("-", "").isalnum():
        raise ValueError("tag must be letters, digits and hyphens only (it becomes part of file names)")


def check_protocol(tag, n_trials, max_steps, seeds, arms=None):
    """Non-protocol sweeps (wrong trial count, horizon or seed count) must be labelled `smoke...`
    so that they cannot be mistaken for the equal-budget tuning runs (D-014, D-017)."""
    if any(s < MIN_SELECTION_SEED for s in seeds):
        raise ValueError(f"selection seeds must be >= {MIN_SELECTION_SEED} (0-99 are reserved for "
                         f"final runs and earlier experiments, so selection and final seeds stay disjoint)")
    horizon = expected_steps(arms) if arms else SWEEP_STEPS
    off = (n_trials != N_TRIALS or max_steps != horizon or len(seeds) != N_SELECTION_SEEDS)
    if off and not tag.startswith("smoke"):
        raise ValueError(f"non-protocol settings (trials={n_trials}, max_steps={max_steps}, "
                         f"seeds={list(seeds)}); protocol is {N_TRIALS} trials, {horizon} steps, "
                         f"{N_SELECTION_SEEDS} seeds. Start the tag with 'smoke' to run it anyway.")
    return off


def plan_jobs(tag, arms, seeds, n_trials=N_TRIALS, max_steps=SWEEP_STEPS, root=SWEEP_ROOT):
    """All jobs, ordered trial-major then arm then seed, so a stopped sweep stays balanced."""
    trials = {a: sample_trials(a, tag, n_trials) for a in arms}
    return [Job(tag, a, i, int(s), trials[a][i], max_steps, str(root))
            for i in range(n_trials) for a in arms for s in seeds]


def write_manifest(tag, arm, seeds, n_trials, max_steps, root=SWEEP_ROOT):
    """Record the sampled trials once. On resume, the sampled trials must be identical."""
    trials = sample_trials(arm, tag, n_trials)
    path = pathlib.Path(root) / tag / f"{arm}_trials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = dict(tag=tag, arm=arm, n_trials=n_trials, max_steps=max_steps, seeds=list(seeds),
               selection_target=SELECTION_TARGET, trials=trials)
    if path.exists():
        old = json.loads(path.read_text())
        if old["trials"] != trials or old["max_steps"] != max_steps:
            raise RuntimeError(f"{path} exists with different trials or max_steps; "
                               f"the search space changed since this sweep started. Use a new tag.")
        merged = sorted(set(old["seeds"]) | set(seeds))
        if merged != old["seeds"]:
            doc["seeds"] = merged
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(doc, indent=1) + "\n")
            os.replace(tmp, path)
        return path
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)
    return path


@lru_cache(maxsize=1)
def _git_info():
    def run(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=REPO).stdout.strip()
    return run("rev-parse", "HEAD"), bool(run("status", "--porcelain", "--untracked-files=no"))


def config_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]


def _default_runner(cfg, device):
    from src import train
    return train.run(cfg, device)


def run_job(job, device="auto", runner=None):
    """Run one (arm, trial, seed) and write its raw log. Returns 'skipped' if the file exists.
    Raw files are never overwritten: the log is written to a temp file and renamed into place."""
    out = job.path
    if out.exists():
        return "skipped"
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = build_cfg(job.arm, job.hp, job.seed, job.tag, job.max_steps)
    log = (runner or _default_runner)(cfg, device)
    commit, dirty = _git_info()
    header = {"_header": True,
              "run_id": f"{datetime.date.today():%Y%m%d}_sweep{job.tag}_{job.arm}_t{job.trial:02d}_s{job.seed}",
              "config": cfg, "config_hash": config_hash(cfg), "git_commit": commit, "git_dirty": dirty,
              "sweep": {"tag": job.tag, "arm": job.arm, "trial": job.trial, "hp": job.hp}}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(header) + "\n")
        for row in log:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, out)
    return "done"


# --- reading logs and scoring -----------------------------------------------------------------
def load_run(path):
    """(header, rows) of one raw log."""
    with open(path) as f:
        lines = [json.loads(line) for line in f if line.strip()]
    return lines[0], lines[1:]


def score_run(rows, target=SELECTION_TARGET, late_k=LATE_K, crossing=DEFAULT_CROSSING):
    """Selection score of one run. `score` is the FLOPs at the evaluation where the run reaches the
    target under `crossing` (src/crossing.py), or the full-run FLOPs if it never does."""
    if not rows:
        raise ValueError("empty run")
    budget = rows[-1]["flops"]
    late = float(np.mean([r["val_acc"] for r in rows[-late_k:]]))
    i = crossing_index([r["val_acc"] for r in rows], target, crossing)
    if i is not None:
        r = rows[i]
        return dict(reached=True, steps=r["step"], flops=r["flops"], score=r["flops"],
                    budget=budget, final_val=rows[-1]["val_acc"], late_val=late)
    return dict(reached=False, steps=None, flops=None, score=budget,
                budget=budget, final_val=rows[-1]["val_acc"], late_val=late)


def summarize_trial(per_seed):
    """per_seed: {seed: score_run(...)} -> trial-level summary used for selection."""
    scores = [s["score"] for s in per_seed.values()]
    return dict(score=float(np.mean(scores)),
                n_reached=sum(s["reached"] for s in per_seed.values()),
                n_seeds=len(per_seed),
                late_val=float(np.mean([s["late_val"] for s in per_seed.values()])))


def select_best(trials):
    """trials: list of dicts with keys trial, score, late_val. Lower score wins; ties go to the
    higher late_val, then the lower trial index (D-017)."""
    return min(trials, key=lambda t: (t["score"], -t["late_val"], t["trial"]))


def collect_sweep(tag, arms=None, root=SWEEP_ROOT, target=SELECTION_TARGET, crossing=DEFAULT_CROSSING):
    """Read a sweep directory. Returns {arm: {"trials": [...], "incomplete": [...], "meta": {...}}}.
    A trial is complete when every seed listed in the arm's manifest has a log. Scores use `crossing`."""
    base = pathlib.Path(root) / tag
    if not base.exists():
        raise FileNotFoundError(base)
    found = sorted(p.name[:-len("_trials.json")] for p in base.glob("*_trials.json"))
    out = {}
    for arm in (arms or found):
        mpath = base / f"{arm}_trials.json"
        if not mpath.exists():
            raise FileNotFoundError(f"no manifest for arm {arm!r} in {base}")
        meta = json.loads(mpath.read_text())
        runs = {}
        for p in sorted(base.glob(f"{arm}_t*_s*.jsonl")):
            hdr, rows = load_run(p)
            sw = hdr["sweep"]
            if sw["arm"] != arm:        # e.g. "meet" must not swallow "meet_ao" files
                continue
            runs.setdefault(sw["trial"], {"hp": sw["hp"], "seeds": {}, "cfg": hdr["config"]})
            runs[sw["trial"]]["seeds"][hdr["config"]["seed"]] = dict(
                score_run(rows, target, crossing=crossing), path=str(p),
                complete=rows[-1]["step"] == hdr["config"]["max_steps"])
        want = set(meta["seeds"])
        trials, incomplete = [], []
        for i in range(meta["n_trials"]):
            r = runs.get(i)
            ok = r is not None and set(r["seeds"]) >= want and all(r["seeds"][s]["complete"] for s in want)
            if not ok:
                incomplete.append(i)
                continue
            per_seed = {s: r["seeds"][s] for s in sorted(want)}
            trials.append(dict(trial=i, hp=r["hp"], cfg=r["cfg"], per_seed=per_seed,
                               **summarize_trial(per_seed)))
        out[arm] = dict(trials=trials, incomplete=incomplete, meta=meta)
    return out


def tuned_config(trial_cfg, tag, arm, source_note, crossing=DEFAULT_CROSSING):
    """Config for the final runs of the selected trial: same hyperparameters, seed reset to 0
    (final seeds are passed with --seed), stage named after the tuning pass, sweep arm and crossing
    rule (so that configs selected under different rules cannot be mixed up in run ids).
    The horizon (max_steps) is kept from the sweep: cosine schedules depend on it."""
    cfg = dict(trial_cfg)
    cfg.update(seed=0, stage=f"final-{tag}-{arm}-{crossing}")
    header = (f"# Selected by D-017/D-018 from sweep '{tag}', arm '{arm}', crossing rule '{crossing}'.\n"
              f"# {source_note}\n"
              f"# Run final seeds with: python -m src.train --config <this file> --seed N\n")
    return header + yaml.safe_dump(cfg, sort_keys=False)


# --- statistics -------------------------------------------------------------------------------
def bootstrap_ci(x, n_boot=10000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_pct_change(ref, grp, n_boot=10000, alpha=0.05, seed=0):
    """Paired bootstrap over seeds of mean(grp)/mean(ref) - 1, in percent. ref and grp are aligned
    by seed. Negative = group needs less than the reference. Returns (point, lo, hi)."""
    ref, grp = np.asarray(ref, dtype=float), np.asarray(grp, dtype=float)
    if ref.shape != grp.shape:
        raise ValueError("paired arrays must have the same length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ref), size=(n_boot, len(ref)))
    stat = 100.0 * (grp[idx].mean(axis=1) / ref[idx].mean(axis=1) - 1.0)
    point = 100.0 * (grp.mean() / ref.mean() - 1.0)
    return float(point), float(np.quantile(stat, alpha / 2)), float(np.quantile(stat, 1 - alpha / 2))


def group_scores(paths, targets, crossing=DEFAULT_CROSSING):
    """{seed: {target: score_run(...)}} for a set of final-run logs. Duplicate seeds are an error
    (they usually mean the glob matched two different configurations)."""
    out = {}
    for p in paths:
        hdr, rows = load_run(p)
        seed = hdr["config"]["seed"]
        if seed in out:
            raise ValueError(f"seed {seed} appears twice in one group (check the glob); second file: {p}")
        out[seed] = {t: score_run(rows, t, crossing=crossing) for t in targets}
    return out


def cross_seed_check(trials, seeds):
    """Selection-bias check for ONE arm: pick the best trial using only seed a, then score that trial
    on seed b; average over the two directions (for exactly two selection seeds). Returns
    (score_selected_on_one_seed_tested_on_the_other, [(selected_trial, held_out_score), ...]).
    The in-sample winning score is optimistic because the winner was picked on the same seeds."""
    if len(seeds) != 2:
        raise ValueError("cross_seed_check needs exactly two selection seeds")
    out = []
    for a, b in ((seeds[0], seeds[1]), (seeds[1], seeds[0])):
        best = min(trials, key=lambda t: (t["per_seed"][a]["score"], t["trial"]))
        out.append((best["trial"], best["per_seed"][b]["score"]))
    return float(np.mean([s for _, s in out])), out


# --- pre-registered three-way outcome (D-019) ----------------------------------------------------
def margin_verdict(point, lo, hi, margin=15.0, shift=None):
    """Three-way outcome for one target. `point`, `lo`, `hi` are the paired percentage change of mean
    FLOPs-to-target against the reference and its confidence interval (negative = fewer FLOPs).
      supported     point change <= -margin and the interval excludes zero (hi < 0); if `shift` (the
                    percentage change between two independent tunings of the reference) is given, the
                    gain must also exceed it in size, otherwise the outcome is inconclusive
      refuted       the interval excludes every gain of `margin` percent or more (lo > -margin)
      inconclusive  anything else"""
    if point <= -margin and hi < 0:
        if shift is not None and abs(point) <= abs(shift):
            return "inconclusive"
        return "supported"
    if lo > -margin:
        return "refuted"
    return "inconclusive"


def shift_value(changes, rule):
    """Re-tuning shift of the reference (D-019 point 3, extended in D-023) from the paired percentage changes of the
    further tunings of the reference against the reference. A "supported" verdict needs the gain to exceed it.
      max_abs     the largest absolute change (a worse tuning counts as much as a better one; D-019's form)
      max_gain    the largest improvement of any further tuning over the reference (0 if none is better)
      median_abs  the median absolute change"""
    changes = [float(c) for c in changes]
    if rule == "max_abs":
        return max(abs(c) for c in changes)
    if rule == "max_gain":
        return max(0.0, max(-c for c in changes))
    if rule == "median_abs":
        return float(np.median([abs(c) for c in changes]))
    raise ValueError(f"unknown shift rule {rule!r}; choose max_abs, max_gain or median_abs")


def overall_verdict(verdicts):
    """Outcome over the primary targets: supported or refuted only if every target agrees."""
    verdicts = list(verdicts)
    if verdicts and all(v == "supported" for v in verdicts):
        return "supported"
    if verdicts and all(v == "refuted" for v in verdicts):
        return "refuted"
    return "inconclusive"

# Check C (D-033, DR-026, src/deepnet.py): a deep plain MLP trained with SGD and momentum 0.9 (config `optimizer: sgd`). One family of arms per
# candidate depth of the depth probe (DEEP_DEPTHS), written `dp<depth>_<arm>`; only the family of the depth chosen by the pre-written depth rule
# is tuned (tag t20; t21 is a second, independent tuning of `dp<depth>_base`, the noise reference). Search spaces as in the note: lr log
# 1e-3 to 3e-1 and wd log 1e-6 to 1e-3 (SGD), act and schedule as usual; B: lam_aux, aux_sched; D: lam_meet, lam_inv, warmup_steps; the
# selective arm (kept fraction 0.3, no warm-up, top rows: the f2 winner of setting study 2) and the meeting network (equal-cost node, post-
# activation state) are tuned on the same four dimensions (the meeting network also on mn_scale). The dataset is MNIST (targets 0.95 and 0.97).
DEEP_DEPTHS = (8, 10, 12, 14, 16, 24, 32)      # 10, 12, 14 added after the first probe (DR-029): the zone between depth 8 (no weak backprop) and 16 (no training)
DEEP_ARM_NAMES = ("base", "deepsup", "meet", "sel30", "mn_fwd")
_SGD = {"lr": ("log", 1e-3, 3e-1), "wd": ("log", 1e-6, 1e-3)}
_DEEP_SPECS = {
    "base":    ("base", {}, {}),
    "deepsup": ("deepsup", {}, {"lam_aux": ("log", 1e-2, 1.0), "aux_sched": ("choice", ["const", "linear"])}),
    "meet":    ("meet", {}, {"lam_meet": ("log", 1e-3, 10.0), "lam_inv": ("log", 1e-2, 1.0), "warmup_steps": ("choice", [200, 500, 1000])}),
    "sel30":   ("selective", {"sel_frac": 0.3, "sel_warmup": 0, "sel_mode": "top"}, {}),
    "mn_fwd":  ("mn_fwd", {}, {"mn_scale": ("log", 3.0, 30.0)}),
}
for _d in DEEP_DEPTHS:
    for _n, (_arm, _fixed, _extra) in _DEEP_SPECS.items():
        SWEEP_ARMS[f"dp{_d}_{_n}"] = (_arm, {**_fixed, "depth": _d, "width": 128, "optimizer": "sgd", "momentum": 0.9}, {**_SGD, **_extra})
DEEP_SWEEP_ARMS = tuple(f"dp{d}_{n}" for d in DEEP_DEPTHS for n in DEEP_ARM_NAMES)


def deep_arms(depth):
    """The sweep arms of one candidate depth."""
    if depth not in DEEP_DEPTHS:
        raise ValueError(f"depth must be one of {DEEP_DEPTHS}")
    return tuple(f"dp{depth}_{n}" for n in DEEP_ARM_NAMES)
