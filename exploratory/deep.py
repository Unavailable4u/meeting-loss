"""Check C (docs/notes/deep-mlp-sgd.md, D-033, DR-026): the method families on a deep PLAIN MLP trained with SGD and momentum (MNIST).
Exploratory (D-015). The rules are fixed BEFORE any run; nothing here is a method claim.

Phase 0, the depth probe (`scripts/run_depth_probe.py`, tag mc0): arm A (relu, wd 1e-4, constant lr, SGD momentum 0.9, 3,000 steps) at depths
{8, 10, 12, 14, 16, 24, 32} x lr {0.01, 0.03, 0.1} on the seeds 3100 and 3101; per run the first-layer and last-layer gradient norms (mean over steps 100
to 500). DEPTH RULE (`choose_depth`): at each depth take the learning rates at which A reaches 0.95 (rule `two` of D-018) in BOTH seeds
within 3,000 steps; the best of them is the one with the fewest mean FLOPs to 0.95. The chosen depth is the smallest one that has such a
learning rate AND a gradient-norm ratio first/last layer (mean over the two seeds, at that learning rate) of at most 0.1 (the premise: backprop is
measurably weak). If no depth meets the ratio, the deepest depth that reaches 0.95 is chosen and the premise is recorded as NOT MET (the check
then tests the premise only weakly). If no depth reaches 0.95, the outcome is STOP: report, do not weaken the targets. The choice is written once
to configs/deep/depth.json.
AMENDMENT (DR-029, 2026-11-29, made after the first probe, disclosed as post-hoc): the first probe used the depths {8, 16, 24, 32}. It chose depth 8
with the premise NOT MET (gradient ratio 1.66; A reached 0.95 with lr 0.03) and showed that depths 16, 24 and 32 do not train at all (accuracy about
0.10 at every learning rate, ratio about 1e-4): the candidate set missed the zone where backprop is weak but still works. The depths 10, 12 and 14
were added with the same rule (nothing else changed); the 24 runs of the first probe are kept and only the 18 new runs are made. If the extended rule
chooses another depth, the first choice is kept as configs/deep/depth_first_rule.json (`run_depth_probe.py --replace-depth`).

Phase 1, tuning (tags t20 for the arms `dp<depth>_<arm>` of `src.sweep.deep_arms(depth)`, t21 for a second tuning of `dp<depth>_base`): 25
trials x 2 selection seeds (20000, 20001 and 21000, 21001), 3,000 steps, selection target 0.97, rule `two`, misses charged the whole run.

Phase 2, the comparison, tag c1: groups A, A2 (second tuning), B (deep supervision), D (meeting loss at the middle state), S (selective backward
pass, kept fraction 0.3, no warm-up, tuned), M (meeting network, arm mn_fwd, equal-cost node), seeds 2800 to 2809 (paired), targets 0.95 and 0.97,
rule `two`, misses charged the whole run, FLOPs counted as in every study.
RULES (per target, paired change of the mean FLOPs, `margin_verdict` of D-019, margin 15%, the re-tuning shift of A = A2 against A by `max_gain`;
both targets must agree; a positive verdict also needs the group to reach BOTH targets in at least 8 of 10 seeds, the repair of E-037):
  D (the check C rule, interval 97.5% because two comparisons share the error budget): SUPPORTED if D against A is positive at both targets and D
    against B has a point estimate below 0 with the 97.5% interval below 0 at both targets (reach condition on D); REFUTED if D against A is
    negative at both targets (the interval excludes a 15% gain), whatever B does; else INCONCLUSIVE. "No support here", not proof.
  B against A: HELPS / NO HELP / INCONCLUSIVE; S against A: HOLDS / DOES NOT HOLD / INCONCLUSIVE; M against A: HELPS / NO HELP / INCONCLUSIVE
    (95% intervals, same rule, reach condition on the positive verdict).
  A group that reaches the low target in fewer than 5 of 10 seeds is FAILS TO REACH whatever else the rule says (A itself too: then the
  comparison is void and the output says so).
Descriptive, never deciding: steps, final accuracy (mean of the last 5 evaluations), reach counts, the probe's gradient norms, A2's shift.
"""
import copy
import json
import pathlib

import numpy as np
import yaml

from exploratory import meetnet as mn
from src.sweep import DEEP_ARM_NAMES, DEEP_DEPTHS, margin_verdict, paired_pct_change, shift_value

ROOT = pathlib.Path(__file__).resolve().parents[1]
TARGETS = (0.95, 0.97)
SHIFT_RULE = "max_gain"
MARGIN = 15.0
REACH_OK, REACH_FAIL = 0.8, 0.5
GRAD_RATIO_MAX = 0.1
PROBE_TARGET = 0.95
PROBE = dict(seeds=(3100, 3101), depths=DEEP_DEPTHS, lrs=(0.01, 0.03, 0.1), wd=1e-4, steps=3000, tag="mc0")
ALPHA_D = 0.025                                      # D's two comparisons share the error budget
TAGS = {"c1": dict(seeds=tuple(range(2800, 2810)), t_main="t20", t_second="t21", sel_seeds=((20000, 20001), (21000, 21001)))}
# group -> (kind, arm name of src.sweep.DEEP_ARM_NAMES, role)
GROUPS = {"A": ("tuned", "base", "reference"), "A2": ("tuned2", "base", "reference"), "B": ("tuned", "deepsup", "test"),
          "D": ("tuned", "meet", "test"), "S": ("tuned", "sel30", "test"), "M": ("tuned", "mn_fwd", "test")}
LABELS = {"D": ("SUPPORTED", "REFUTED"), "B": ("HELPS", "NO HELP"), "M": ("HELPS", "NO HELP"), "S": ("HOLDS", "DOES NOT HOLD")}


# ------------------------------------------------------------------ phase 0: the depth probe
def grad_norms(cfg, seed, steps=500, device="cpu", data=None, first=100):
    """Phase 0 diagnostic: train arm A for `steps` steps (plain autograd, the config's optimizer) and return the mean over steps `first`..`steps`
    of the weight-gradient norm of every Linear layer and the ratio first layer / last layer (NaN if the run diverged)."""
    from src.deepnet import make_model
    from src.model import compute_losses
    from src.train import build_optimizer
    from src.utils import set_seed
    cfg = {**cfg, "seed": seed}
    set_seed(seed)
    if data is None:
        from src.data import get_data
        data = get_data(cfg["batch_size"], seed)
    loader = data[0]
    model = make_model(cfg).to(device)
    opt, sched = build_optimizer(model, cfg)
    norms, step = [], 0
    while step < steps:
        for x, y in loader:
            loss, _, _, _ = compute_losses(model, x.to(device), y.to(device), cfg, step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norms.append([float(l.weight.grad.norm()) for l in model.linears])
            opt.step()
            sched.step()
            step += 1
            if step >= steps:
                break
    arr = np.array(norms)[min(first, steps - 1):]
    per = arr.mean(0)
    ratio = float(per[0] / per[-1]) if np.isfinite(per).all() and per[-1] > 0 else float("nan")
    return dict(per_layer=[float(v) for v in per], ratio=ratio)


def probe_stage(depth, lr):
    return f"probe-mc0-d{depth}-lr{lr:g}"


def probe_config(depth, lr, repo=None):
    """Arm A at one depth and learning rate: the template defaults plus the fixed probe settings (nothing tuned)."""
    cfg = yaml.safe_load(open((repo or ROOT) / "configs" / "template_all_options.yaml"))
    cfg.update(arm="base", depth=depth, width=128, optimizer="sgd", momentum=0.9, act="relu", lr=lr, wd=PROBE["wd"], lr_schedule="constant",
               max_steps=PROBE["steps"], stage=probe_stage(depth, lr), seed=0)
    return cfg


def choose_depth(table, ratio_max=GRAD_RATIO_MAX):
    """table: {depth: {lr: {"reached": [bool per seed], "flops": [float per seed], "ratio": [float per seed]}}} -> dict(depth, lr, premise_met,
    outcome, per_depth). See the module docstring for the rule."""
    per, ok = {}, []
    for d in sorted(table):
        cands = [(float(np.mean(v["flops"])), lr) for lr, v in table[d].items() if all(v["reached"]) and np.isfinite(v["flops"]).all()]
        if not cands:
            per[d] = dict(reaches=False, lr=None, ratio=None, ratio_ok=False)
            continue
        flops, lr = min(cands)
        ratio = float(np.mean(table[d][lr]["ratio"]))
        per[d] = dict(reaches=True, lr=lr, ratio=ratio, ratio_ok=bool(ratio <= ratio_max), flops=flops)
        ok.append(d)
    both = [d for d in ok if per[d]["ratio_ok"]]
    if both:
        d = both[0]
        return dict(depth=d, lr=per[d]["lr"], premise_met=True, outcome="CHOSEN: the smallest depth that reaches 0.95 with a gradient ratio of at most 0.1", per_depth=per)
    if ok:
        d = ok[-1]
        return dict(depth=d, lr=per[d]["lr"], premise_met=False,
                    outcome="CHOSEN, PREMISE NOT MET: no depth has a gradient ratio of at most 0.1 while reaching 0.95; the deepest depth that reaches it", per_depth=per)
    return dict(depth=None, lr=None, premise_met=False, outcome="STOP: arm A reaches 0.95 at no depth within 3,000 steps; report, do not weaken the targets", per_depth=per)


def depth_path(repo=None):
    return (repo or ROOT) / "configs" / "deep" / "depth.json"


def chosen_depth(repo=None):
    p = depth_path(repo)
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run scripts/run_depth_probe.py first (the depth rule fixes it); see docs/notes/deep-mlp-sgd.md")
    d = json.load(open(p))
    if d.get("depth") not in DEEP_DEPTHS:
        raise ValueError(f"{p}: depth {d.get('depth')!r} is not a candidate depth {DEEP_DEPTHS}")
    return d


# ------------------------------------------------------------------ phase 2: the plan
def tag_spec(tag):
    return TAGS.get(tag, TAGS["c1"])


def sweep_arm(tag, name, repo=None):
    return f"dp{chosen_depth(repo)['depth']}_{GROUPS[name][1]}"


def stage_name(tag, name):
    return f"deep-{tag}-{name}"


def config_path(tag, name):
    return ROOT / "configs" / "deep" / f"{tag}_{name}.yaml"


def tuned_path(tag, name):
    kind, _, _ = GROUPS[name]
    t = tag_spec(tag)["t_second" if kind == "tuned2" else "t_main"]
    return f"configs/tuned/{t}_{sweep_arm(tag, name)}_two.yaml"


def group_specs(tag="c1", seeds=None):
    seeds = tuple(seeds) if seeds is not None else tag_spec(tag)["seeds"]
    return [dict(name=n, seeds=seeds, role=g[2]) for n, g in GROUPS.items()]


def build_config(spec, tag="c1"):
    """The tuned config of the group, stage renamed; depth, optimizer and horizon are checked against the probe's choice."""
    name = spec["name"]
    path = ROOT / tuned_path(tag, name)
    if not path.exists():
        raise FileNotFoundError(f"{tuned_path(tag, name)} is missing: it comes from a tuning pass that has to be run and selected first "
                                f"(docs/notes/deep-mlp-sgd.md, commands in order)")
    cfg = copy.deepcopy(yaml.safe_load(open(path)))
    d = chosen_depth()
    if cfg.get("depth") != d["depth"] or cfg.get("optimizer") != "sgd":
        raise ValueError(f"group {name}: the tuned config has depth {cfg.get('depth')} and optimizer {cfg.get('optimizer')}, "
                         f"expected depth {d['depth']} and sgd")
    cfg["stage"] = stage_name(tag, name)
    return cfg


def load_group(out_dir, tag, spec):
    return mn.load_group(out_dir, tag, spec, targets=TARGETS, cfg=build_config(spec, tag))


# ------------------------------------------------------------------ rules
def change(ref, grp, alpha=0.05, n_boot=10000, targets=TARGETS):
    return {t: paired_pct_change(ref["flops"][t], grp["flops"][t], n_boot=n_boot, alpha=alpha) for t in targets}


def reach(g, targets=TARGETS):
    return {t: int(sum(g["reached"][t])) for t in targets}


def verdict(ch, shift, reached, n, targets=TARGETS, margin=MARGIN):
    """'supported' / 'refuted' / 'inconclusive' at both targets by the margin rule; a supported verdict also needs REACH_OK of the seeds to
    reach both targets."""
    v = [margin_verdict(*ch[t], margin=margin, shift=None if shift is None else shift[t]) for t in targets]
    if all(x == "supported" for x in v):
        return "inconclusive" if any(reached[t] < REACH_OK * n for t in targets) else "supported"
    if all(x == "refuted" for x in v):
        return "refuted"
    return "inconclusive"


def analyze(scores, targets=TARGETS, n_boot=10000):
    res = dict(targets=targets, groups={}, void=False)
    a = scores["A"]
    n = len(a["seeds"])
    res["a_reached"] = reach(a, targets)
    res["void"] = res["a_reached"][targets[0]] < REACH_FAIL * n
    a2 = change(a, scores["A2"], n_boot=n_boot, targets=targets)
    shift = {t: shift_value([a2[t][0]], SHIFT_RULE) for t in targets}
    res["shift"], res["a2_vs_a"] = shift, a2
    for name in ("B", "D", "S", "M"):
        g = scores[name]
        reached = reach(g, targets)
        alpha = ALPHA_D if name == "D" else 0.05
        ch = change(a, g, alpha=alpha, n_boot=n_boot, targets=targets)
        v = verdict(ch, shift, reached, n, targets)
        q = dict(change=ch, reached=reached, raw=v)
        if reached[targets[0]] < REACH_FAIL * n:
            q["verdict"] = "FAILS TO REACH"
        elif name == "D":
            vb = change(scores["B"], g, alpha=ALPHA_D, n_boot=n_boot, targets=targets)
            q["vs_b"] = vb
            beats_b = all(vb[t][0] < 0 and vb[t][2] < 0 for t in targets)
            q["verdict"] = "SUPPORTED" if v == "supported" and beats_b else "REFUTED" if v == "refuted" else "INCONCLUSIVE"
        else:
            pos, neg = LABELS[name]
            q["verdict"] = pos if v == "supported" else neg if v == "refuted" else "INCONCLUSIVE"
        res["groups"][name] = q
    return res


def report(scores, res, depth_info=None):
    targets = res["targets"]
    f = lambda c: f"{c[0]:+6.1f}% [{c[1]:+.0f},{c[2]:+.0f}]"
    L = ["Check C: deep plain MLP with SGD" + (f", depth {depth_info['depth']}, premise {'MET' if depth_info['premise_met'] else 'NOT MET'}" if depth_info else "")
         + f"; targets {targets[0]} / {targets[1]}; FLOPs to target, misses charged the full run",
         f"{'group':5s} {'reach lo/hi':>11s} {'final acc':>9s} {'GFLOPs lo/hi':>14s}"]
    for n, g in scores.items():
        gf = [np.mean(g["flops"][t]) / 1e9 for t in targets]
        L.append(f"{n:5s} {sum(g['reached'][targets[0]])}/{len(g['seeds'])} {sum(g['reached'][targets[1]])}/{len(g['seeds'])}   {np.mean(g['final']):9.4f} {gf[0]:7.1f} /{gf[1]:6.1f}")
    L.append("")
    if res["void"]:
        L.append("VOID: arm A reaches the low target in fewer than 5 of 10 seeds; no comparison is meaningful")
    L.append("Re-tuning shift of A (A2 against A, max_gain): " + ", ".join(f"{t}: {res['shift'][t]:.1f}%" for t in targets)
             + "   (A2 against A: " + ", ".join(f(res["a2_vs_a"][t]) for t in targets) + ")")
    for name, q in res["groups"].items():
        extra = "" if "vs_b" not in q else "  | against B (97.5%): " + " | ".join(f(q["vs_b"][t]) for t in targets)
        L.append(f"{name} against A{' (97.5%)' if name == 'D' else ''}: " + " | ".join(f(q["change"][t]) for t in targets)
                 + f"  reached {q['reached']}{extra}  ->  {q['verdict']}")
    return "\n".join(L)
