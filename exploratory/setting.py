"""Setting study (docs/notes/setting-fmnist.md, D-031, DR-024): the three method families of Studies 1, 1b and 2 on another dataset.
Exploratory (D-015). The rules are fixed BEFORE any run on the dataset, and so are the targets (src/datasets.py: from a probe of arm A).

Tag f1: Fashion-MNIST, the 784-256-128-256-10 MLP, AdamW, 3,000 steps, seeds 2500-2509 (paired), every arm tuned on the dataset
(tuning tag t17: the arms of `src.sweep.FMNIST_SWEEP_ARMS`, 25 trials x 2 seeds, selection target = the dataset's high target; t18: a
second, independent tuning of arm A, the noise reference). Metric: FLOPs to the dataset's two targets (rule `two` of D-018, misses
charged the whole run, FLOPs as counted by src/flops.py and src/sb.py), paired change of the mean, 95% bootstrap interval.
Groups (reference A = arm A tuned on the dataset, A2 its second tuning, S the shallow net tuned):
  Study 2   S20 = selective backward pass at 20% of the rows by loss, no warm-up, A's hyperparameters (the arm confirmed on MNIST, E-027)
            SBT = Selective-Backprop tuned (t17)
  Study 1   D = meeting loss at the middle state (arm D tuned), B = deep supervision (tuned)
  Study 1b  M1m, M1f, M1t, M2m, M3m, M3f of exploratory/meetnet.py (tuned on the dataset)
RULES
  Study 2 and Study 1 (S20, D, B against A; S20 also against SBT): margin rule of D-019 per target (`margin_verdict`: point change <= -15%
    and the interval excludes 0 gives the positive verdict; the interval excluding every gain of 15% gives the negative one; else
    INCONCLUSIVE); the positive verdict also needs the gain to exceed the re-tuning shift of A (A2 against A, rule `max_gain`); both
    targets must agree. Labels: S20 HOLDS / DOES NOT HOLD / INCONCLUSIVE (the claim C-24 wording), D and B HELPS / NO HELP /
    INCONCLUSIVE. Against SBT no shift is applied (as H10).
  Study 1b: the group verdicts and the readings of exploratory/meetnet.py (EXCELS, ..., against A and against S, at the dataset's targets).
  A group that reaches the low target in fewer than 5 of 10 seeds is reported as FAILS TO REACH whatever else the rule says.

Tag f2 (setting study 2, docs/notes/setting-fmnist-selective.md, D-032): why does S20 plateau 0.8 points below A on Fashion-MNIST (F-033)? Seven variants on
the SAME seeds as f1 (2500-2509), compared with the f1 runs of A, A2, S20 and SBT (paired):
  S30, S50          kept fraction 0.3 and 0.5, no warm-up, A's hyperparameters       S20w100, S30w100   warm-up of 100 full-backward steps (as in E-010)
  R20               20% of the rows at RANDOM, no warm-up (the control: fewer rows, no selection by loss)
  TS20, TS50        S at kept fraction 0.2 / 0.5, no warm-up, tuned on the dataset (tag t19: 25 trials x 2 seeds, selection target = high target)
  Rules: each variant against A by the margin rule above WITH one addition, because of the flaw found in E-037: the positive verdict (HOLDS) also needs
  at least 8 of 10 seeds to reach BOTH targets, otherwise INCONCLUSIVE. FIXED BY <variants> if at least one variant HOLDS, else NOT FIXED (a HOLDS among
  seven comparisons is a candidate for a confirmatory run, never a claim). Plateau reading (R20 against S20, mean final accuracy, 95% interval):
  LOSS SELECTION LOWERS THE PLATEAU if R20 is at least 0.3 points higher with the interval above 0; FEWER ROWS, NOT SELECTION if the interval lies inside
  +-0.3 points; else UNCLEAR. Final accuracy against A is reported for every variant (points, 95% interval), never deciding.

Tag g1 (setting study 3, docs/notes/setting-cifar-mlp.md, D-035): CIFAR-10 on flattened pixels (3,072 inputs, the same 4-layer MLP, AdamW, 3,000 steps,
45,000 / 5,000 split), seeds 2900-2909 (paired), every arm tuned on the dataset (t22: 25 trials x 2 seeds, selection target = the dataset's high target;
t23: a second tuning of A). Targets from the probe (`scripts/probe_dataset.py --dataset cifar10`, committed before any other run). Groups:
  references  A (base tuned), A2 (t23), S (shallow tuned)
  Study 2     S30, S50 = selective backward pass at kept fraction 0.3 / 0.5, no warm-up, A's hyperparameters; TS30 = the same at 0.3 tuned (t22);
              SBT = Selective-Backprop tuned
  Study 1     D (meeting loss, tuned), B (deep supervision, tuned)
  Study 1b    M1m, M1f (the meeting network at the equal-cost node k = 1, matching / forward readout, tuned)
  Rules (fixed before any run on the dataset): S30, S50, TS30, D, B against A by the margin rule above (margin 15%, interval excludes 0, gain above the
  re-tuning shift of A, both targets agree) WITH the reach condition of f2: a positive verdict needs at least 8 of 10 seeds to reach BOTH targets, else
  INCONCLUSIVE; a group that reaches the low target in fewer than 5 of 10 seeds is FAILS TO REACH; if A itself does, the whole comparison is VOID.
  Labels: selective groups HOLDS / DOES NOT HOLD / INCONCLUSIVE, D and B HELPS / NO HELP / INCONCLUSIVE. The primary selective group is S30 (the fraction
  confirmed on Fashion-MNIST, F-036); S30 is also compared with SBT (no shift, as H10). Study 1b: the group verdicts of exploratory/meetnet.py against A
  and against S. Final accuracy against A (points, 95% interval) is reported for every group, never deciding. Seven or more comparisons are made, so a
  single HOLDS is a candidate for a confirmatory run, never a claim.

Tag g2 (setting study 3b, docs/notes/setting-cifar-selective.md, D-036): the winning selective variants of the other settings on CIFAR-10, where S30, S50 and
TS30 failed (g1, F-038). Four groups on the SAME seeds as g1 (2900-2909), all with A's tuned hyperparameters (no new tuning), compared with the g1 runs of
A, A2, S30 and S50 (paired):
  S20w0 (kept 0.2, no warm-up: the MNIST winner, F-025)   S30w100 (kept 0.3, warm-up of 100 full-backward steps)
  R30 (30% of the rows at RANDOM, no warm-up: the control, fewer rows without selection)   S70 (kept 0.7, no warm-up)
  Rules (fixed before any run): each variant against A by the margin rule above with the reach condition of f2 (HOLDS needs at least 8 of 10 seeds at BOTH
  targets), FAILS TO REACH below 5 of 10 seeds at the low target, VOID if A fails. Readings: (1) ANY SELECTIVE VARIANT HOLDS: <names> if S20w0, S30w100 or S70
  HOLDS (R30 is a control and is not counted), else NO SELECTIVE VARIANT HOLDS; R30 alone HOLDING is reported as RANDOM ROWS HOLD. (2) selection or rows: R30
  against S30 (same fraction, same cost per step; mean final accuracy, 95% interval): LOSS SELECTION LOWERS ACCURACY if R30 is at least 0.3 points higher with
  the interval above 0; LOSS SELECTION HELPS if R30 is at least 0.3 points lower with the interval below 0; FEWER ROWS, NOT SELECTION if the interval lies
  inside +-0.3 points; else UNCLEAR. (3) trend: mean final accuracy by kept fraction 0.2, 0.3, 0.5, 0.7, 1.0 (A): MONOTONE IN THE FRACTION if strictly
  increasing, else NOT MONOTONE (descriptive). Final accuracy against A is reported for every variant, never deciding. Four comparisons: a HOLDS is a candidate
  for a confirmatory run, never a claim.

Tag h1 (setting study 4, docs/notes/setting-cifar-cnn.md, D-037): CIFAR-10 images with a small plain CNN (src/convnet.py: three 3x3 convolutions 8-16-32
channels, a 128-dimensional middle state, two Linear layers; AdamW, 3,000 steps, 45,000 / 5,000 split), dataset name `cifar10cnn`, seeds 3200-3209 (paired),
arms A, B, D tuned on the dataset (t24: 25 trials x 2 selection seeds, selection target = the dataset's high target; t25: a second tuning of A). Targets
from the probe (`scripts/probe_dataset.py --dataset cifar10cnn`, committed before any other run). The meeting network and the shallow control of Study 1b
are MLP constructions and are not run; Selective-Backprop and a tuned selective arm are not part of this tag. Groups:
  references  A (base tuned), A2 (t25)        Study 1  D (meeting loss, tuned), B (deep supervision, tuned)
  Study 2     S30, S50 = selective backward pass at kept fraction 0.3 / 0.5, no warm-up, A's hyperparameters;  R30 = 30% of the rows at RANDOM (control)
  Rules (fixed before any run): S30, S50, R30, D and B against A by the margin rule above (margin 15%, interval excludes 0, gain above the re-tuning shift
  of A, both targets agree) WITH the reach condition (HOLDS / HELPS needs at least 8 of 10 seeds at BOTH targets, else INCONCLUSIVE); FAILS TO REACH below
  5 of 10 seeds at the low target; the whole comparison is VOID if A fails. Selection or rows: R30 against S30 on mean final accuracy as in g2 (LOSS
  SELECTION LOWERS ACCURACY / LOSS SELECTION HELPS / FEWER ROWS, NOT SELECTION / UNCLEAR, 0.3 points). Final accuracy against A is reported, never deciding.
  Five comparisons: a HOLDS or HELPS is a candidate for a confirmatory run, never a claim.
"""
import copy
import pathlib

import numpy as np
import yaml

from exploratory import meetnet as mn
from src.datasets import dataset_targets
from src.sweep import margin_verdict, paired_pct_change, shift_value

ROOT = pathlib.Path(__file__).resolve().parents[1]
MARGIN = 15.0
REACH_OK = 0.8
PLATEAU_PTS = 0.3
SHIFT_RULE = "max_gain"
SELECTIVE = dict(arm="selective", sel_frac=0.2, sel_warmup=0, sel_mode="top")
# tag -> dataset, seeds, tuning tags (t_main: every arm; t_second: second tuning of A; t_extra: tuned selective arms of f2)
TAGS = {"f1": dict(dataset="fmnist", seeds=tuple(range(2500, 2510)), t_main="t17", t_second="t18"),
        "f2": dict(dataset="fmnist", seeds=tuple(range(2500, 2510)), t_main="t17", t_second="t18", t_extra="t19", refs_from="f1"),
        # g1: reach = the reach condition and the FAILS TO REACH / VOID rules apply to every comparison; margin = the groups compared with A by the margin rule
        "g1": dict(dataset="cifar10", seeds=tuple(range(2900, 2910)), t_main="t22", t_second="t23", groups="g1", reach=True, primary="S30",
                   margin=("S30", "S50", "TS30", "D", "B")),
        # h1: the small CNN (D-037); rows = the selection-or-rows reading R30 against S30
        "h1": dict(dataset="cifar10cnn", seeds=tuple(range(3200, 3210)), t_main="t24", t_second="t25", groups="h1", reach=True, primary="S30",
                   margin=("S30", "S50", "R30", "D", "B"), rows=True),
        # g2: the same seeds and the same tuned configs as g1; refs_from = the tag whose runs are the references (same seeds)
        "g2": dict(dataset="cifar10", seeds=tuple(range(2900, 2910)), t_main="t22", t_second="t23", groups="g2", reach=True, refs_from="g1"),
        # h2 (D-047): Selective-Backprop tuned on the CNN (t32: arms c_sb, c_sb1), on the seeds of h1; the references are the h1 runs
        "h2": dict(dataset="cifar10cnn", seeds=tuple(range(3200, 3210)), t_main="t32", t_second="t25", groups="h2", reach=True, refs_from="h1"),
        # h3 (D-048, post-hoc): the best beta-2 tuning trial of t32 (configs/tuned/t32_c_sb09_two.yaml) on the same seeds and references
        "h3": dict(dataset="cifar10cnn", seeds=tuple(range(3200, 3210)), t_main="t32", t_second="t25", groups="h3", reach=True, refs_from="h1")}
# group -> (kind, sweep arm of the tuning tag, role)
GROUPS = {
    "A": ("tuned", "f_base", "reference"), "A2": ("tuned2", "f_base", "reference"), "S": ("tuned", "f_shallow", "reference"),
    "S20": ("derived", "f_base", "test"), "SBT": ("tuned", "f_sb", "test"),
    "D": ("tuned", "f_meet", "test"), "B": ("tuned", "f_deepsup", "test"),
    "M1m": ("tuned", "f_mn_match", "test"), "M1f": ("tuned", "f_mn_fwd", "test"), "M1t": ("tuned", "f_mn_table", "test"),
    "M2m": ("tuned", "f_mn_match_k2", "test"), "M3m": ("tuned", "f_mn_match_k3", "test"), "M3f": ("tuned", "f_mn_fwd_k3", "test"),
}
MN_GROUPS = ("M1m", "M1f", "M1t", "M2m", "M3m", "M3f")
# f2: group -> (kind, sweep arm, role, config updates); `derived` = arm A's tuned config with the updates, `tuned3` = tag t_extra
_SEL = lambda frac, warm, mode="top": dict(arm="selective", sel_frac=frac, sel_warmup=warm, sel_mode=mode)
GROUPS_F2 = {
    "S30": ("derived", "f_base", "test", _SEL(0.3, 0)), "S50": ("derived", "f_base", "test", _SEL(0.5, 0)),
    "S20w100": ("derived", "f_base", "test", _SEL(0.2, 100)), "S30w100": ("derived", "f_base", "test", _SEL(0.3, 100)),
    "R20": ("derived", "f_base", "control", _SEL(0.2, 0, "random")),
    "TS20": ("tuned3", "f_sel20", "test", {}), "TS50": ("tuned3", "f_sel50", "test", {}),
}
GROUPS_G1 = {
    "A": ("tuned", "g_base", "reference", {}), "A2": ("tuned2", "g_base", "reference", {}), "S": ("tuned", "g_shallow", "reference", {}),
    "S30": ("derived", "g_base", "test", _SEL(0.3, 0)), "S50": ("derived", "g_base", "test", _SEL(0.5, 0)),
    "TS30": ("tuned", "g_sel30", "test", {}), "SBT": ("tuned", "g_sb", "test", {}),
    "D": ("tuned", "g_meet", "test", {}), "B": ("tuned", "g_deepsup", "test", {}),
    "M1m": ("tuned", "g_mn_match", "test", {}), "M1f": ("tuned", "g_mn_fwd", "test", {}),
}
GROUPS_G2 = {
    "S20w0": ("derived", "g_base", "test", _SEL(0.2, 0)), "S30w100": ("derived", "g_base", "test", _SEL(0.3, 100)),
    "R30": ("derived", "g_base", "control", _SEL(0.3, 0, "random")), "S70": ("derived", "g_base", "test", _SEL(0.7, 0)),
}
GROUPS_H1 = {
    "A": ("tuned", "c_base", "reference", {}), "A2": ("tuned2", "c_base", "reference", {}),
    "B": ("tuned", "c_deepsup", "test", {}), "D": ("tuned", "c_meet", "test", {}),
    "S30": ("derived", "c_base", "test", _SEL(0.3, 0)), "S50": ("derived", "c_base", "test", _SEL(0.5, 0)),
    "R30": ("derived", "c_base", "control", _SEL(0.3, 0, "random")),
}
GROUPS_H2 = {"SBT2": ("tuned", "c_sb", "test", {}), "SBT1": ("tuned", "c_sb1", "test", {})}
GROUPS_H3 = {"SBT2b": ("tuned", "c_sb09", "test", {})}     # post-hoc (D-048): trial 9 of the c_sb sweep
H2_REFS = ("A", "A2", "S30", "R30")          # read from the h1 runs (same seeds)
G2_REFS = ("A", "A2", "S30", "S50")          # read from the g1 runs (same seeds)
F2_REFS = ("A", "A2", "S20", "SBT")          # read from the f1 runs (same seeds)
F2_VARIANTS = tuple(GROUPS_F2)


def groups_of(tag):
    """name -> (kind, sweep arm, role, updates) of a plan."""
    if tag_spec(tag).get("groups") == "g1":
        return GROUPS_G1
    if tag_spec(tag).get("groups") == "g2":
        return GROUPS_G2
    if tag_spec(tag).get("groups") == "h1":
        return GROUPS_H1
    if tag_spec(tag).get("groups") == "h2":
        return GROUPS_H2
    if tag_spec(tag).get("groups") == "h3":
        return GROUPS_H3
    if tag_spec(tag).get("t_extra"):
        return GROUPS_F2
    return {n: (k, a, r, SELECTIVE if k == "derived" else {}) for n, (k, a, r) in GROUPS.items()}


def tag_spec(tag):
    """Registered tag; an unregistered tag (smoke runs) behaves like f1."""
    return TAGS.get(tag, TAGS["f1"])


def stage_name(tag, name):
    return f"set-{tag}-{name}"


def config_path(tag, name):
    return ROOT / "configs" / "setting" / f"{tag}_{name}.yaml"


def tuned_path(tag, name):
    kind, arm, _, _ = groups_of(tag)[name]
    t = tag_spec(tag)[{"tuned2": "t_second", "tuned3": "t_extra"}.get(kind, "t_main")]
    return f"configs/tuned/{t}_{arm}_two.yaml"


def _load_yaml(rel):
    path = ROOT / rel
    if not path.exists():
        raise FileNotFoundError(f"{rel} is missing: it comes from a tuning pass that has to be run and selected first "
                                f"(docs/notes/setting-fmnist.md, commands in order)")
    return yaml.safe_load(open(path))


def group_specs(tag="f1", seeds=None):
    seeds = tuple(seeds) if seeds is not None else tag_spec(tag)["seeds"]
    return [dict(name=n, seeds=seeds, role=g[2]) for n, g in groups_of(tag).items()]


def build_config(spec, tag="f1"):
    """Derived config: the tuned config of the group (S20: arm A's with the selective keys), stage renamed, dataset checked."""
    name = spec["name"]
    kind, _, _, updates = groups_of(tag)[name]
    cfg = copy.deepcopy(_load_yaml(tuned_path(tag, name)))
    if cfg.get("dataset") != tag_spec(tag)["dataset"]:
        raise ValueError(f"group {name}: the tuned config is for dataset {cfg.get('dataset')!r}, expected {tag_spec(tag)['dataset']!r}")
    if kind == "derived":
        cfg.update(updates)
    if name in MN_GROUPS and not tag_spec(tag).get("t_extra"):
        want = {"M1": 1, "M2": 2, "M3": 3}[name[:2]]
        if cfg.get("mn_k", 1) != want:
            raise ValueError(f"group {name}: tuned config has mn_k {cfg.get('mn_k')}, expected {want}")
    cfg["stage"] = stage_name(tag, name)
    return cfg


def targets_of(tag):
    return dataset_targets(tag_spec(tag)["dataset"], ROOT)


def load_group(out_dir, tag, spec):
    return mn.load_group(out_dir, tag, spec, targets=targets_of(tag), cfg=build_config(spec, tag))


# ------------------------------------------------------------------ rules
_POS = {"D": "HELPS", "B": "HELPS"}           # every other name (S20, S30, S50, TS30, ...) is a selective group: HOLDS / DOES NOT HOLD
_NEG = {"D": "NO HELP", "B": "NO HELP"}


def decide_margin(name, change, shift=None, margin=MARGIN, targets=None, reached=None, n=10):
    """Margin rule of D-019 for S20, D or B against A: change[t] = (point, lo, hi) FLOPs change; shift[t] = the re-tuning shift of A (or
    None). Both targets must agree."""
    targets = targets or tuple(change)
    v = [margin_verdict(*change[t], margin=margin, shift=None if shift is None else shift[t]) for t in targets]
    if all(x == "supported" for x in v):
        if reached is not None and any(reached[t] < REACH_OK * n for t in targets):
            return "INCONCLUSIVE"                       # f2: a gain needs most seeds to reach both targets (the flaw of E-037)
        return _POS.get(name, "HOLDS")
    if all(x == "refuted" for x in v):
        return _NEG.get(name, "DOES NOT HOLD")
    return "INCONCLUSIVE"


def analyze(scores, targets, n_boot=10000, tag="f1"):
    """Everything the report needs: shift of A, margin verdicts of the selective groups, D and B, the Study 1b group verdicts and readings.
    Tags with `reach` (g1) add the reach condition, FAILS TO REACH, VOID and the accuracy against A."""
    spec = tag_spec(tag)
    names, primary, strict = spec.get("margin", ("S20", "D", "B")), spec.get("primary", "S20"), spec.get("reach", False)
    res = {"targets": targets, "margin": {}, "mn": None, "primary": primary}
    n_a = len(scores["A"]["seeds"])
    res["void"] = bool(strict and sum(scores["A"]["reached"][targets[0]]) < 0.5 * n_a)
    a2 = mn.change(scores["A"], scores["A2"], n_boot=n_boot, targets=targets)
    shift = {t: shift_value([a2[t][0]], SHIFT_RULE) for t in targets}
    res["shift"], res["a2_vs_a"] = shift, a2
    for name in names:
        g = scores[name]
        n = len(g["seeds"])
        ch = mn.change(scores["A"], g, n_boot=n_boot, targets=targets)
        reached = {t: int(sum(g["reached"][t])) for t in targets}
        q = dict(change=ch, reached=reached)
        if strict:
            q["acc_vs_a"] = acc_diff(scores["A"]["final"], g["final"], n_boot)
            q["verdict"] = ("FAILS TO REACH" if reached[targets[0]] < 0.5 * n
                            else decide_margin(name, ch, shift, targets=targets, reached=reached, n=n))
            if res["void"]:
                q["verdict"] = "VOID (A fails to reach)"
        else:
            q["verdict"] = decide_margin(name, ch, shift, targets=targets)
        res["margin"][name] = q
    if "SBT" in scores:
        ch = mn.change(scores["SBT"], scores[primary], n_boot=n_boot, targets=targets)
        res["s20_vs_sbt"] = dict(change=ch, verdict=decide_margin(primary, ch, None, targets=targets))
    if spec.get("rows") and "R30" in scores and "S30" in scores:
        d = acc_diff(scores["S30"]["final"], scores["R30"]["final"], n_boot)
        res["rows"] = dict(r30_minus_s30=d, verdict="LOSS SELECTION LOWERS ACCURACY" if d[0] >= PLATEAU_PTS and d[1] > 0
                           else "LOSS SELECTION HELPS" if d[0] <= -PLATEAU_PTS and d[2] < 0
                           else "FEWER ROWS, NOT SELECTION" if d[1] > -PLATEAU_PTS and d[2] < PLATEAU_PTS else "UNCLEAR")
    sub = {n: scores[n] for n in ("A", "S") + MN_GROUPS if n in scores}
    res["mn"] = mn.analyze(sub, n_boot=n_boot, targets=targets) if any(n in scores for n in MN_GROUPS) else None
    return res


def report(scores, res, tag="f1"):
    targets = res["targets"]
    f = lambda c: f"{c[0]:+6.1f}% [{c[1]:+.0f},{c[2]:+.0f}]"
    lines = [f"Setting study, tag {tag} (dataset {tag_spec(tag)['dataset']}; targets {targets[0]} / {targets[1]}; FLOPs to target, misses charged the full run)",
             f"{'group':5s} {'reach lo/hi':>11s} {'final acc':>9s} {'GFLOPs lo/hi':>14s}"]
    for n, g in scores.items():
        gf = [np.mean(g["flops"][t]) / 1e9 for t in targets]
        lines.append(f"{n:5s} {sum(g['reached'][targets[0]])}/{len(g['seeds'])} {sum(g['reached'][targets[1]])}/{len(g['seeds'])}   {np.mean(g['final']):9.4f} {gf[0]:7.1f} /{gf[1]:6.1f}")
    lines.append("")
    lines.append("Re-tuning shift of A (A2 against A, max_gain): " + ", ".join(f"{t}: {res['shift'][t]:.1f}%" for t in targets)
                 + "   (A2 against A: " + ", ".join(f(res["a2_vs_a"][t]) for t in targets) + ")")
    for name, q in res["margin"].items():
        acc = f"  accuracy {q['acc_vs_a'][0]:+.2f} pts [{q['acc_vs_a'][1]:+.2f},{q['acc_vs_a'][2]:+.2f}]" if "acc_vs_a" in q else ""
        lines.append(f"{name} against A: " + " | ".join(f(q["change"][t]) for t in targets) + f"  reached {q['reached']}{acc}  ->  {q['verdict']}")
    if "s20_vs_sbt" in res:
        q = res["s20_vs_sbt"]
        lines.append(f"{res.get('primary', 'S20')} against SBT: " + " | ".join(f(q["change"][t]) for t in targets) + f"  ->  {q['verdict']}")
    if res.get("void"):
        lines.append("VOID: A reaches the low target in fewer than 5 of 10 seeds, the comparison is not interpretable")
    if "rows" in res:
        d = res["rows"]["r30_minus_s30"]
        lines.append(f"selection or rows: R30 minus S30 {d[0]:+.2f} points [{d[1]:+.2f}, {d[2]:+.2f}] -> {res['rows']['verdict']}")
    if res["mn"]:
        lines.append("")
        lines.append(mn.report({"A": scores["A"], "S": scores["S"], **{n: scores[n] for n in res["mn"]["groups"]}}, res["mn"], targets,
                               title="Study 1b groups (FLOPs change against A and against S)"))
    return "\n".join(lines)


# ------------------------------------------------------------------ setting study 2 (f2)
def acc_diff(a, b, n_boot=10000, seed=0):
    """Mean of b minus mean of a in points, 95% percentile interval (runs resampled independently)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = [b[rng.integers(0, len(b), len(b))].mean() - a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)]
    return 100 * (b.mean() - a.mean()), 100 * float(np.quantile(d, 0.025)), 100 * float(np.quantile(d, 0.975))


def analyze_f2(scores, targets, n_boot=10000):
    """scores holds the f2 variants and the f1 references A, A2, S20, SBT (same seeds). Margin verdicts with the reach condition, the plateau
    reading, final accuracies against A."""
    res = {"targets": targets, "variants": {}}
    a2 = mn.change(scores["A"], scores["A2"], n_boot=n_boot, targets=targets)
    shift = {t: shift_value([a2[t][0]], SHIFT_RULE) for t in targets}
    res["shift"], res["a2_vs_a"] = shift, a2
    names = ("S20",) + tuple(n for n in F2_VARIANTS if n in scores)
    for name in names:
        g = scores[name]
        ch = mn.change(scores["A"], g, n_boot=n_boot, targets=targets)
        reached = {t: int(sum(g["reached"][t])) for t in targets}
        res["variants"][name] = dict(change=ch, reached=reached, acc_vs_a=acc_diff(scores["A"]["final"], g["final"], n_boot),
                                     verdict=decide_margin("S", ch, shift, targets=targets, reached=reached, n=len(g["seeds"])))
    holds = [n for n, q in res["variants"].items() if q["verdict"] == "HOLDS" and n != "S20"]
    res["fixed"] = f"FIXED BY {', '.join(holds)}" if holds else "NOT FIXED"
    if "R20" in scores:
        d = acc_diff(scores["S20"]["final"], scores["R20"]["final"], n_boot)
        res["plateau"] = dict(r20_minus_s20=d, verdict="LOSS SELECTION LOWERS THE PLATEAU" if d[0] >= PLATEAU_PTS and d[1] > 0
                              else "FEWER ROWS, NOT SELECTION" if d[1] > -PLATEAU_PTS and d[2] < PLATEAU_PTS else "UNCLEAR")
    return res


def report_f2(scores, res, tag="f2"):
    targets = res["targets"]
    f = lambda c: f"{c[0]:+6.1f}% [{c[1]:+.0f},{c[2]:+.0f}]"
    lines = [f"Setting study 2, tag {tag} (Fashion-MNIST; targets {targets[0]} / {targets[1]}; seeds paired with f1; FLOPs to target, misses charged the full run)",
             f"{'group':8s} {'reach lo/hi':>11s} {'final acc':>9s} {'vs A (pts)':>22s}  {'FLOPs vs A lo':>16s} {'hi':>16s}  verdict"]
    lines.append("Re-tuning shift of A (A2 against A, max_gain): " + ", ".join(f"{t}: {res['shift'][t]:.1f}%" for t in targets))
    for n, q in res["variants"].items():
        g = scores[n]
        a = q["acc_vs_a"]
        lines.append(f"{n:8s} {q['reached'][targets[0]]}/{len(g['seeds'])} {q['reached'][targets[1]]}/{len(g['seeds'])}   {np.mean(g['final']):9.4f} "
                     f"{a[0]:+6.2f} [{a[1]:+.2f},{a[2]:+.2f}]  {f(q['change'][targets[0]]):>16s} {f(q['change'][targets[1]]):>16s}  {q['verdict']}")
    lines.append("")
    lines.append(res["fixed"])
    if "plateau" in res:
        d = res["plateau"]["r20_minus_s20"]
        lines.append(f"plateau: R20 minus S20 {d[0]:+.2f} points [{d[1]:+.2f}, {d[2]:+.2f}] -> {res['plateau']['verdict']}")
    return "\n".join(lines)


# ------------------------------------------------------------------ setting study 3b (g2, D-036)
G2_FRACTIONS = (("S20w0", 0.2), ("S30", 0.3), ("S50", 0.5), ("S70", 0.7), ("A", 1.0))


def analyze_g2(scores, targets, n_boot=10000):
    """scores holds the g2 groups and the g1 references A, A2, S30, S50 (same seeds). Returns res with `variants` (as analyze_f2, so that the CSV writer of
    f2 serves), `selective` (reading 1), `rows` (reading 2) and `trend` (reading 3)."""
    n_a = len(scores["A"]["seeds"])
    res = {"targets": targets, "variants": {}, "void": bool(sum(scores["A"]["reached"][targets[0]]) < 0.5 * n_a)}
    a2 = mn.change(scores["A"], scores["A2"], n_boot=n_boot, targets=targets)
    shift = {t: shift_value([a2[t][0]], SHIFT_RULE) for t in targets}
    res["shift"], res["a2_vs_a"] = shift, a2
    for name in tuple(GROUPS_G2):
        g = scores[name]
        n = len(g["seeds"])
        ch = mn.change(scores["A"], g, n_boot=n_boot, targets=targets)
        reached = {t: int(sum(g["reached"][t])) for t in targets}
        v = ("VOID (A fails to reach)" if res["void"] else "FAILS TO REACH" if reached[targets[0]] < 0.5 * n
             else decide_margin("S", ch, shift, targets=targets, reached=reached, n=n))
        res["variants"][name] = dict(change=ch, reached=reached, acc_vs_a=acc_diff(scores["A"]["final"], g["final"], n_boot), verdict=v)
    holds = [n for n in ("S20w0", "S30w100", "S70") if res["variants"][n]["verdict"] == "HOLDS"]
    res["selective"] = (f"ANY SELECTIVE VARIANT HOLDS: {', '.join(holds)}" if holds else
                        "RANDOM ROWS HOLD (R30 alone)" if res["variants"]["R30"]["verdict"] == "HOLDS" else "NO SELECTIVE VARIANT HOLDS")
    d = acc_diff(scores["S30"]["final"], scores["R30"]["final"], n_boot)
    res["rows"] = dict(r30_minus_s30=d, verdict="LOSS SELECTION LOWERS ACCURACY" if d[0] >= PLATEAU_PTS and d[1] > 0
                       else "LOSS SELECTION HELPS" if d[0] <= -PLATEAU_PTS and d[2] < 0
                       else "FEWER ROWS, NOT SELECTION" if d[1] > -PLATEAU_PTS and d[2] < PLATEAU_PTS else "UNCLEAR")
    means = [(n, f, float(np.mean(scores[n]["final"]))) for n, f in G2_FRACTIONS]
    res["trend"] = dict(means=means, verdict="MONOTONE IN THE FRACTION" if all(a[2] < b[2] for a, b in zip(means, means[1:])) else "NOT MONOTONE")
    return res


def report_g2(scores, res, tag="g2"):
    targets = res["targets"]
    f = lambda c: f"{c[0]:+6.1f}% [{c[1]:+.0f},{c[2]:+.0f}]"
    lines = [f"Setting study 3b, tag {tag} (dataset cifar10; targets {targets[0]} / {targets[1]}; seeds paired with g1; FLOPs to target, misses charged the full run)",
             f"{'group':8s} {'reach lo/hi':>11s} {'final acc':>9s} {'vs A (pts)':>22s}  {'FLOPs vs A lo':>16s} {'hi':>16s}  verdict"]
    lines.append("Re-tuning shift of A (A2 against A, max_gain): " + ", ".join(f"{t}: {res['shift'][t]:.1f}%" for t in targets))
    for n, q in res["variants"].items():
        g = scores[n]
        a = q["acc_vs_a"]
        lines.append(f"{n:8s} {q['reached'][targets[0]]}/{len(g['seeds'])} {q['reached'][targets[1]]}/{len(g['seeds'])}   {np.mean(g['final']):9.4f} "
                     f"{a[0]:+6.2f} [{a[1]:+.2f},{a[2]:+.2f}]  {f(q['change'][targets[0]]):>16s} {f(q['change'][targets[1]]):>16s}  {q['verdict']}")
    if res.get("void"):
        lines.append("VOID: A reaches the low target in fewer than 5 of 10 seeds, the comparison is not interpretable")
    lines += ["", res["selective"]]
    d = res["rows"]["r30_minus_s30"]
    lines.append(f"selection or rows: R30 minus S30 {d[0]:+.2f} points [{d[1]:+.2f}, {d[2]:+.2f}] -> {res['rows']['verdict']}")
    lines.append("trend (mean final accuracy by kept fraction): " + "  ".join(f"{n} ({fr}) {m:.4f}" for n, fr, m in res["trend"]["means"]) + f" -> {res['trend']['verdict']}")
    return "\n".join(lines)


# ------------------------------------------------------------------ setting study 4b (h2, D-047)
def analyze_h2(scores, targets, n_boot=10000, groups=None):
    """scores holds the h2 groups SBT2, SBT1 and the h1 references A, A2, S30, R30 (same seeds). Returns res with `variants` (as analyze_f2, so that the CSV
    writer of f2 serves) and `primary` (the verdict of SBT2). Margin rule of D-019 with the reach condition, FAILS TO REACH and VOID as in g2."""
    n_a = len(scores["A"]["seeds"])
    res = {"targets": targets, "variants": {}, "void": bool(sum(scores["A"]["reached"][targets[0]]) < 0.5 * n_a)}
    a2 = mn.change(scores["A"], scores["A2"], n_boot=n_boot, targets=targets)
    shift = {t: shift_value([a2[t][0]], SHIFT_RULE) for t in targets}
    res["shift"], res["a2_vs_a"] = shift, a2
    groups = tuple(groups or GROUPS_H2)
    for name in groups:
        g = scores[name]
        n = len(g["seeds"])
        ch = mn.change(scores["A"], g, n_boot=n_boot, targets=targets)
        reached = {t: int(sum(g["reached"][t])) for t in targets}
        v = ("VOID (A fails to reach)" if res["void"] else "FAILS TO REACH" if reached[targets[0]] < 0.5 * n
             else decide_margin(name, ch, shift, targets=targets, reached=reached, n=n))
        res["variants"][name] = dict(change=ch, reached=reached, acc_vs_a=acc_diff(scores["A"]["final"], g["final"], n_boot), verdict=v)
    res["primary"] = res["variants"][groups[0]]["verdict"]
    res["groups"] = groups
    return res


def report_h2(scores, res, tag="h2"):
    targets = res["targets"]
    f = lambda c: f"{c[0]:+6.1f}% [{c[1]:+.0f},{c[2]:+.0f}]"
    lines = [f"Setting study 4b, tag {tag} (dataset cifar10cnn; targets {targets[0]} / {targets[1]}; seeds paired with h1; FLOPs to target, misses charged the full run)",
             f"{'group':8s} {'reach lo/hi':>11s} {'final acc':>9s} {'vs A (pts)':>22s}  {'FLOPs vs A lo':>16s} {'hi':>16s}  verdict"]
    lines.append("Re-tuning shift of A (A2 against A, max_gain): " + ", ".join(f"{t}: {res['shift'][t]:.1f}%" for t in targets))
    for n in res.get("groups", ("SBT2", "SBT1")):
        q, g = res["variants"][n], scores[n]
        a = q["acc_vs_a"]
        lines.append(f"{n:8s} {q['reached'][targets[0]]}/{len(g['seeds'])} {q['reached'][targets[1]]}/{len(g['seeds'])}   {np.mean(g['final']):9.4f} "
                     f"{a[0]:+6.2f} [{a[1]:+.2f},{a[2]:+.2f}]  {f(q['change'][targets[0]]):>16s} {f(q['change'][targets[1]]):>16s}  {q['verdict']}")
    for n in ("A", "A2", "S30", "R30"):                      # context from h1, same seeds
        g = scores[n]
        lines.append(f"{n:8s} {int(sum(g['reached'][targets[0]]))}/{len(g['seeds'])} {int(sum(g['reached'][targets[1]]))}/{len(g['seeds'])}   {np.mean(g['final']):9.4f}   (h1 reference)")
    if res.get("void"):
        lines.append("VOID: A reaches the low target in fewer than 5 of 10 seeds, the comparison is not interpretable")
    first = res.get("groups", ("SBT2",))[0]
    lines += ["", f"primary group {first}: {res['primary']}"]
    if tag == "h3":
        lines.append("POST-HOC (D-048): the configuration was chosen after the h2 results; read with SBT2 and SBT1 of h2, never as a claim on its own")
    return "\n".join(lines)


def analyze_h3(scores, targets, n_boot=10000):
    """The post-hoc group of D-048 (SBT2b) with the h2 rules."""
    return analyze_h2(scores, targets, n_boot=n_boot, groups=tuple(GROUPS_H3))


def report_h3(scores, res, tag="h3"):
    return report_h2(scores, res, tag)
