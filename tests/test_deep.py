"""Check C (docs/notes/deep-mlp-sgd.md, D-033, DR-026): the deep plain MLP, the SGD option, the deep selective step, the sweep arms, the depth rule,
the comparison rules, and the runners (scripts/run_depth_probe.py, scripts/run_deep.py).

The tests the note asks for first:
1. a config without `depth` or `optimizer` builds exactly what it built before (test_default_paths_unchanged)
2. the deep selective backward equals autograd (test_deep_selective_matches_autograd)
3. the deep MLP exposes the MeetNet interface, so arms base, deepsup and meet train (test_deep_arms_train)
4. the depth rule picks what the note says (test_depth_rule_*)
"""
import json
import pathlib
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, TensorDataset

from exploratory import deep
from src import sweep
from src.deepnet import DEEP_ARMS, DeepMLP, make_model
from src.model import MeetNet, compute_losses
from src.selective import selective_step
from src.train import build_optimizer, run

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scripts_loader import load_script  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]


def _loaders(n=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    proto = torch.randn(10, 784, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    x = proto[y] + 2.0 * torch.randn(n, 784, generator=g)
    return (DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed), drop_last=True),
            DataLoader(TensorDataset(x[:128], y[:128]), batch_size=128))


# ------------------------------------------------------------------ the network
def test_default_paths_unchanged():
    assert isinstance(make_model(dict(arm="base", act="relu")), MeetNet)
    assert isinstance(make_model(dict(arm="meet", act="tanh")), MeetNet)
    assert make_model(dict(arm="mn_fwd", act="relu")).dims == (784, 256, 128, 256, 10)
    opt, _ = build_optimizer(MeetNet(arm="base"), dict(lr=1e-3, wd=1e-4, max_steps=10))
    assert isinstance(opt, torch.optim.AdamW)
    with pytest.raises(ValueError):
        build_optimizer(MeetNet(arm="base"), dict(lr=1e-3, wd=1e-4, max_steps=10, optimizer="adam"))


def test_sgd_option():
    m = DeepMLP("base", 6, 16)
    opt, _ = build_optimizer(m, dict(lr=0.1, wd=1e-4, max_steps=10, optimizer="sgd", momentum=0.9))
    g = opt.param_groups[0]
    assert isinstance(opt, torch.optim.SGD) and g["momentum"] == 0.9 and not g["nesterov"] and g["weight_decay"] == 1e-4


@pytest.mark.parametrize("depth", [2, 3, 8, 17])
def test_deep_layout(depth):
    m = DeepMLP("meet", depth, 32)
    lin = [mod for mod in m.modules() if isinstance(mod, torch.nn.Linear)]
    assert len(m.linears) == depth and m.low[0].in_features == 784 and m.linears[-1].out_features == 10
    assert len(lin) == depth + (depth - m.m)                        # the network's layers once each, plus G (same depth as F_up)
    h = m.low(torch.randn(4, 784))
    assert h.shape == (4, 32) and m.up(h).shape == (4, 10) and m(torch.randn(4, 784)).shape == (4, 10)
    assert m.G(torch.randn(4, 10)).shape == h.shape
    assert len(list(m.parameters())) == len(set(id(p) for p in m.parameters()))          # no layer registered twice


def test_deep_mid_state_is_pre_activation_and_split_is_in_the_middle():
    m = DeepMLP("base", 8, 16)
    assert m.m == 4 and isinstance(m.low[-1], torch.nn.Linear) and isinstance(m.up[0], torch.nn.ReLU)
    assert isinstance(make_model(dict(arm="deepsup", depth=8)).aux, torch.nn.Linear)


def test_deep_arm_and_width_checks():
    with pytest.raises(ValueError):
        DeepMLP("ae", 8)
    with pytest.raises(ValueError):
        DeepMLP("base", 1)
    assert make_model(dict(arm="meet", depth=8, width=64)).width == 64
    assert set(DEEP_ARMS) == {"base", "deepsup", "selective", "meet"}


@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_deep_selective_matches_autograd(act):
    torch.manual_seed(0)
    m = DeepMLP("selective", 9, 24, act)
    x, y = torch.randn(32, 784), torch.randint(0, 10, (32,))
    _, k, idx = selective_step(m, x, y, dict(sel_frac=1.0), 0)
    assert k == 32 and idx is None
    g1 = [p.grad.clone() for p in m.parameters()]
    for p in m.parameters():
        p.grad = None
    F.cross_entropy(m(x), y).backward()
    assert max((a - p.grad).abs().max().item() for a, p in zip(g1, m.parameters())) < 1e-6
    for p in m.parameters():
        p.grad = None
    loss, k, idx = selective_step(m, x, y, dict(sel_frac=0.25, sel_warmup=0), 0)      # partial: the kept rows' gradient divided by B
    assert k == 8 and len(idx) == 8
    g2 = [p.grad.clone() for p in m.parameters()]
    for p in m.parameters():
        p.grad = None
    (F.cross_entropy(m(x[idx]), y[idx], reduction="sum") / 32).backward()
    assert max((a - p.grad).abs().max().item() for a, p in zip(g2, m.parameters())) < 1e-6
    assert loss.item() == pytest.approx(F.cross_entropy(m(x), y).item(), rel=1e-5)
    # the kept rows are the highest-loss ones
    losses = F.cross_entropy(m(x), y, reduction="none")
    assert set(idx.tolist()) == set(torch.topk(losses, 8).indices.tolist())
    # sel_scale k divides by the number of kept rows instead
    for p in m.parameters():
        p.grad = None
    selective_step(m, x, y, dict(sel_frac=0.25, sel_warmup=0, sel_scale="k"), 0)
    g3 = [p.grad.clone() for p in m.parameters()]
    assert all(torch.allclose(b, a * 4, atol=1e-6) for a, b in zip(g2, g3))


def test_deep_arms_train(monkeypatch):
    import src.data as data
    monkeypatch.setattr(data, "get_data", lambda batch_size, seed, **kw: _loaders())
    base = dict(seed=0, batch_size=32, max_steps=60, eval_every=20, lr=0.05, wd=1e-4, act="relu", depth=6, width=32, optimizer="sgd", momentum=0.9)
    for arm, extra in (("base", {}), ("deepsup", dict(lam_aux=0.3)), ("meet", dict(lam_meet=0.1, lam_inv=1.0, warmup_steps=20)),
                       ("selective", dict(sel_frac=0.3, sel_warmup=0, sel_mode="top")), ("mn_fwd", dict(mn_scale=10.0)),
                       ("mn_match", dict(mn_scale=10.0)), ("shallow", {})):
        log = run({**base, **extra, "arm": arm}, "cpu")
        assert len(log) == 3 and all(np.isfinite(r["val_acc"]) for r in log), arm
        assert log[-1]["flops"] > 0
    # the selective step is cheaper than the full step on the same network
    full = run({**base, "arm": "base"}, "cpu")[-1]["flops"]
    sel = run({**base, **dict(sel_frac=0.3, sel_warmup=0, sel_mode="top"), "arm": "selective"}, "cpu")[-1]["flops"]
    assert sel < full


def test_deep_meeting_network_uses_depth_dims():
    m = make_model(dict(arm="mn_fwd", depth=16, width=128))
    assert m.dims == (784,) + (128,) * 15 + (10,) and 1 <= m.k <= 14 and len(m.fwd) == m.k
    assert make_model(dict(arm="shallow", depth=16, mn_k=3)).k == 3


# ------------------------------------------------------------------ sweep arms
def test_deep_sweep_arms():
    assert sweep.DEEP_DEPTHS == (8, 10, 12, 14, 16, 24, 32) and len(sweep.DEEP_SWEEP_ARMS) == 7 * 5 and set(sweep.DEEP_SWEEP_ARMS) <= set(sweep.SWEEP_ARMS)
    for d in sweep.DEEP_DEPTHS:
        for n in sweep.DEEP_ARM_NAMES:
            arm, fixed, extra = sweep.SWEEP_ARMS[f"dp{d}_{n}"]
            assert fixed["depth"] == d and fixed["optimizer"] == "sgd" and fixed["momentum"] == 0.9 and fixed["width"] == 128
            assert extra["lr"] == ("log", 1e-3, 3e-1) and extra["wd"] == ("log", 1e-6, 1e-3)
            assert sweep.arm_dataset(f"dp{d}_{n}") == "mnist"
    assert set(sweep.deep_arms(16)) == {f"dp16_{n}" for n in sweep.DEEP_ARM_NAMES}
    with pytest.raises(ValueError):
        sweep.deep_arms(20)
    t = sweep.sample_trials("dp16_meet", "t20", 5)
    assert all(1e-3 <= x["lr"] <= 3e-1 and 1e-2 <= x["lam_inv"] <= 1.0 and x["warmup_steps"] in (200, 500, 1000) for x in t)
    assert {x["aux_sched"] for x in sweep.sample_trials("dp16_deepsup", "t20", 25)} == {"const", "linear"}
    assert all("mn_scale" in x for x in sweep.sample_trials("dp16_mn_fwd", "t20", 3))
    assert sweep.expected_steps(list(sweep.DEEP_SWEEP_ARMS)) == 3000
    cfg = sweep.build_cfg("dp16_sel30", sweep.sample_trials("dp16_sel30", "t20", 1)[0], 1, "t20")
    assert cfg["arm"] == "selective" and cfg["sel_frac"] == 0.3 and cfg["sel_warmup"] == 0 and cfg["depth"] == 16 and cfg["optimizer"] == "sgd"
    old = {k: v for k, v in sweep.SWEEP_ARMS.items() if not k.startswith("dp")}
    assert "base" in old and sweep.SWEEP_ARMS["base"] == ("base", {}, {})                  # the existing arms are untouched


def test_seeds_are_disjoint_from_the_other_studies():
    from exploratory import meetnet, oracle, setting
    used = set(meetnet.TAGS["mn1"]["seeds"]) | set(setting.TAGS["f1"]["seeds"]) | set(range(1300, 1320)) | set(range(2300, 2320)) | set(range(0, 100))
    for t in oracle.TAGS.values():
        for seeds in t["seeds"].values():
            used |= set(seeds)
    probe = load_script("probe_dataset")
    used |= set(probe.PROBE_SEEDS)
    mine = set(deep.TAGS["c1"]["seeds"]) | set(deep.PROBE["seeds"]) | {s for pair in deep.TAGS["c1"]["sel_seeds"] for s in pair}
    assert not mine & used and len(deep.TAGS["c1"]["seeds"]) == 10


# ------------------------------------------------------------------ the depth rule
def _row(reached, flops, ratio):
    return dict(reached=list(reached), flops=list(flops), ratio=list(ratio))


def test_depth_rule_smallest_depth_with_weak_backprop():
    table = {8: {0.01: _row([1, 1], [5e9, 5e9], [0.5, 0.5]), 0.03: _row([1, 1], [3e9, 3e9], [0.4, 0.4])},         # reaches; ratio 0.4 > 0.1
             16: {0.01: _row([0, 1], [9e9, 5e9], [0.01, 0.01]), 0.1: _row([1, 1], [6e9, 6e9], [0.05, 0.07])},   # reaches at lr 0.1; ratio 0.06
             24: {0.1: _row([1, 1], [8e9, 8e9], [0.001, 0.001])}}
    c = deep.choose_depth(table)
    assert c["depth"] == 16 and c["lr"] == 0.1 and c["premise_met"] and c["outcome"].startswith("CHOSEN:")
    assert c["per_depth"][8]["ratio_ok"] is False and c["per_depth"][16]["ratio"] == pytest.approx(0.06)


def test_depth_rule_best_lr_is_the_cheapest_among_those_reaching_in_both_seeds():
    table = {8: {0.01: _row([1, 1], [9e9, 9e9], [0.01, 0.01]), 0.03: _row([1, 1], [4e9, 4e9], [0.5, 0.5]), 0.1: _row([1, 0], [1e9, 9e9], [0.001, 0.001])}}
    c = deep.choose_depth(table)
    assert c["per_depth"][8]["lr"] == 0.03 and c["premise_met"] is False                 # the best lr's ratio counts, not another lr's


def test_depth_rule_premise_not_met_and_stop():
    table = {8: {0.03: _row([1, 1], [3e9, 3e9], [0.4, 0.4])}, 16: {0.03: _row([1, 1], [4e9, 4e9], [0.3, 0.3])}, 24: {0.03: _row([0, 0], [9e9, 9e9], [0.01, 0.01])}}
    c = deep.choose_depth(table)
    assert c["depth"] == 16 and c["premise_met"] is False and "PREMISE NOT MET" in c["outcome"]            # the deepest that reaches 0.95
    stop = deep.choose_depth({8: {0.03: _row([0, 0], [9e9, 9e9], [0.4, 0.4])}})
    assert stop["depth"] is None and stop["outcome"].startswith("STOP")
    nan = deep.choose_depth({8: {0.03: _row([1, 1], [float("nan"), 3e9], [0.1, 0.1])}})                  # a diverged run is not a success
    assert nan["depth"] is None


def test_probe_config_and_stage_names():
    cfg = deep.probe_config(16, 0.03, REPO)
    assert cfg["arm"] == "base" and cfg["depth"] == 16 and cfg["optimizer"] == "sgd" and cfg["momentum"] == 0.9 and cfg["lr"] == 0.03
    assert cfg["max_steps"] == 3000 and cfg["lr_schedule"] == "constant" and cfg["stage"] == "probe-mc0-d16-lr0.03" and cfg["act"] == "relu"
    assert len({deep.probe_stage(d, lr) for d in deep.PROBE["depths"] for lr in deep.PROBE["lrs"]}) == 21


def test_grad_norms_ratio_shrinks_with_depth():
    cfg = dict(arm="base", depth=12, width=32, optimizer="sgd", momentum=0.9, lr=0.01, wd=1e-4, act="relu", lr_schedule="constant", batch_size=32, max_steps=200)
    g = deep.grad_norms(cfg, 0, steps=120, data=_loaders(), first=20)
    assert len(g["per_layer"]) == 12 and np.isfinite(g["ratio"]) and g["ratio"] < 1.0            # a deep plain net: the first layer sees less gradient
    shallow = deep.grad_norms({**cfg, "depth": 3}, 0, steps=120, data=_loaders(), first=20)
    assert shallow["ratio"] > g["ratio"]


# ------------------------------------------------------------------ plan and configs
@pytest.fixture
def fake_root(tmp_path, monkeypatch):
    (tmp_path / "configs" / "tuned").mkdir(parents=True)
    (tmp_path / "configs" / "deep").mkdir(parents=True)
    (tmp_path / "configs" / "deep" / "depth.json").write_text(json.dumps(dict(depth=8, lr=0.03, premise_met=True)))
    for name, (kind, arm, _) in deep.GROUPS.items():
        t = deep.tag_spec("c1")["t_second" if kind == "tuned2" else "t_main"]
        sw = f"dp8_{arm}"
        hp = dict(lr=0.03, wd=1e-4, act="relu", lr_schedule="constant")
        if arm == "meet":
            hp.update(lam_meet=0.1, lam_inv=0.1, warmup_steps=200)
        if arm == "deepsup":
            hp.update(lam_aux=0.3, aux_sched="const")
        if arm == "mn_fwd":
            hp.update(mn_scale=10.0)
        cfg = sweep.build_cfg(sw, hp, 1000, t)
        cfg.update(seed=0, stage=f"final-{t}-{sw}-two")
        (tmp_path / "configs" / "tuned" / f"{t}_{sw}_two.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(deep, "ROOT", tmp_path)
    return tmp_path


def test_group_specs_and_build_config(fake_root):
    specs = deep.group_specs("c1")
    assert [s["name"] for s in specs] == ["A", "A2", "B", "D", "S", "M"] and {s["seeds"] for s in specs} == {tuple(range(2800, 2810))}
    c = {s["name"]: deep.build_config(s, "c1") for s in specs}
    assert all(v["depth"] == 8 and v["optimizer"] == "sgd" for v in c.values()) and c["S"]["arm"] == "selective" and c["M"]["arm"] == "mn_fwd"
    assert c["A"]["stage"] == "deep-c1-A" and deep.tuned_path("c1", "A2") == "configs/tuned/t21_dp8_base_two.yaml"
    assert deep.tuned_path("c1", "D") == "configs/tuned/t20_dp8_meet_two.yaml"
    assert deep.config_path("c1", "S").name == "c1_S.yaml"


def test_build_config_rejects_a_wrong_depth_or_optimizer(fake_root):
    t = fake_root / "configs" / "tuned" / "t20_dp8_base_two.yaml"
    good = yaml.safe_load(t.read_text())
    t.write_text(yaml.safe_dump({**good, "depth": 16}))                    # a tuned config of another depth than the probe's choice
    with pytest.raises(ValueError, match="depth"):
        deep.build_config({"name": "A", "seeds": (1,)}, "c1")
    t.write_text(yaml.safe_dump({**good, "optimizer": "adamw"}))
    with pytest.raises(ValueError, match="sgd"):
        deep.build_config({"name": "A", "seeds": (1,)}, "c1")
    t.write_text(yaml.safe_dump(good))
    (fake_root / "configs" / "deep" / "depth.json").write_text(json.dumps(dict(depth=20)))
    with pytest.raises(ValueError, match="candidate"):
        deep.chosen_depth()


def test_missing_depth_or_tuned_config_has_a_helpful_error(tmp_path, monkeypatch):
    monkeypatch.setattr(deep, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="run_depth_probe"):
        deep.chosen_depth()
    (tmp_path / "configs" / "deep").mkdir(parents=True)
    (tmp_path / "configs" / "deep" / "depth.json").write_text(json.dumps(dict(depth=8)))
    with pytest.raises(FileNotFoundError, match="tuning pass"):
        deep.build_config({"name": "A", "seeds": (1,)}, "c1")


# ------------------------------------------------------------------ rules
def _score(rng, mean_flops, n=10, reached=10, acc=0.97, targets=deep.TARGETS):
    f = rng.normal(mean_flops, mean_flops * 0.01, n)
    return dict(seeds=list(range(n)), flops={t: list(f) for t in targets}, steps={t: [1000] * n for t in targets},
                reached={t: [i < reached for i in range(n)] for t in targets}, final=[acc] * n, readouts={})


def test_rules_on_a_full_set():
    rng = np.random.default_rng(0)
    means = dict(A=100, A2=98, B=90, D=50, S=60, M=130)
    sc = {n: _score(rng, m) for n, m in means.items()}
    res = deep.analyze(sc, n_boot=500)
    g = res["groups"]
    assert g["D"]["verdict"] == "SUPPORTED" and g["S"]["verdict"] == "HOLDS" and g["M"]["verdict"] == "NO HELP" and not res["void"]
    assert g["B"]["verdict"] == "NO HELP" and "vs_b" in g["D"]          # B -10%: the interval excludes a 15% gain
    text = deep.report(sc, res, dict(depth=8, premise_met=True))
    assert "depth 8, premise MET" in text and "D against A (97.5%)" in text and "SUPPORTED" in text


def test_d_needs_to_beat_b_and_reach():
    rng = np.random.default_rng(1)
    base = dict(A=100, A2=98, B=50, D=50, S=100, M=100)
    res = deep.analyze({n: _score(rng, m) for n, m in base.items()}, n_boot=500)
    assert res["groups"]["D"]["verdict"] == "INCONCLUSIVE"                                  # as cheap as A's gain allows, but not better than B
    sc = {n: _score(rng, m) for n, m in dict(A=100, A2=98, B=100, D=50, S=100, M=100).items()}
    sc["D"] = _score(rng, 50, reached=6)                                                   # cheap but misses a target in 4 of 10 seeds
    assert deep.analyze(sc, n_boot=500)["groups"]["D"]["verdict"] == "INCONCLUSIVE"
    sc["D"] = _score(rng, 50, reached=4)                                                   # reaches the low target in fewer than 5 seeds
    assert deep.analyze(sc, n_boot=500)["groups"]["D"]["verdict"] == "FAILS TO REACH"
    sc["D"] = _score(rng, 150)
    assert deep.analyze(sc, n_boot=500)["groups"]["D"]["verdict"] == "REFUTED"


def test_void_when_a_does_not_reach():
    rng = np.random.default_rng(2)
    sc = {n: _score(rng, 100) for n in deep.GROUPS}
    sc["A"] = _score(rng, 100, reached=3)
    res = deep.analyze(sc, n_boot=300)
    assert res["void"] and "VOID" in deep.report(sc, res)


# ------------------------------------------------------------------ the runners
def test_probe_runner_end_to_end(tmp_path, monkeypatch):
    import src.data as data
    rp = load_script("run_depth_probe")
    monkeypatch.setattr(deep, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "template_all_options.yaml").write_text((REPO / "configs" / "template_all_options.yaml").read_text())
    monkeypatch.setattr(data, "get_data", lambda batch_size, seed, **kw: _loaders())
    with pytest.raises(SystemExit):
        rp.ensure_configs()
    rp.ensure_configs(write=True, repo=tmp_path)
    assert len(list((tmp_path / "configs" / "deep" / "probe").glob("*.yaml"))) == 21
    p = rp.config_file(8, 0.03, tmp_path)
    p.write_text(p.read_text().replace("lr: 0.03", "lr: 0.5"))
    with pytest.raises(SystemExit):
        rp.ensure_configs(repo=tmp_path)
    p.write_text(p.read_text().replace("lr: 0.5", "lr: 0.03"))
    monkeypatch.setattr(deep, "PROBE", {**deep.PROBE, "depths": (8,), "lrs": (0.03, 0.1)})
    out = tmp_path / "probe_out"
    for lr in (0.03, 0.1):
        assert rp.probe_job((8, lr, 3100, str(out), "cpu", 120, 60)) == "done"
    assert rp.probe_job((8, 0.03, 3100, str(out), "cpu", 120, 60)) == "skipped"
    for lr in (0.03, 0.1):
        rp.probe_job((8, lr, 3101, str(out), "cpu", 120, 60))
    monkeypatch.setattr(rp.deep, "PROBE_TARGET", 0.0)                                     # reached at once: the table and the rule run
    table = rp.build_table(out, (3100, 3101), (8,), (0.03, 0.1))
    assert set(table[8]) == {0.03, 0.1} and all(table[8][lr]["reached"] == [True, True] for lr in table[8])
    choice = deep.choose_depth(table, ratio_max=1e9)
    assert choice["depth"] == 8 and "8" in rp.report(table, choice)


def test_deep_runner_end_to_end_on_a_tiny_run(fake_root, tmp_path, monkeypatch):
    import src.data as data
    rd = load_script("run_deep")
    monkeypatch.setattr(deep, "ROOT", fake_root)
    monkeypatch.setattr(data, "get_data", lambda batch_size, seed, **kw: _loaders())
    from src.final import run_final_job
    specs = deep.group_specs("c1", seeds=(1, 2))
    with pytest.raises(SystemExit):
        rd.ensure_configs("c1", specs)
    rd.ensure_configs("c1", specs, write=True)
    rd.ensure_configs("c1", specs)
    jobs = rd.make_jobs("c1", specs, tmp_path / "out")
    assert len(jobs) == 12 and [j.seed for j in jobs[:6]] == [1] * 6 and jobs[0].group == "A"
    runner = lambda cfg, dev: run({**cfg, "max_steps": 60, "eval_every": 10, "batch_size": 32, "width": 24}, dev)
    for job in jobs:
        assert run_final_job(job, "cpu", runner=runner) == "done"
    sc = {s["name"]: deep.load_group(tmp_path / "out", "c1", s) for s in specs}
    assert len(sc["M"]["final"]) == 2
    res = deep.analyze(sc, n_boot=100)
    assert set(res["groups"]) == {"B", "D", "S", "M"}
    monkeypatch.chdir(tmp_path)
    rd.write_csv(sc, res, tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().startswith("group,")


def test_extended_probe_keeps_the_first_runs_and_the_rule_is_unchanged():
    assert deep.PROBE["depths"] == (8, 10, 12, 14, 16, 24, 32) and set((8, 16, 24, 32)) <= set(deep.PROBE["depths"])
    # the stage names of the first probe's depths are those of the extended one, so its 24 runs are found again and only 18 are new
    assert deep.probe_stage(16, 0.03) == "probe-mc0-d16-lr0.03" and "AMENDMENT (DR-029" in deep.__doc__
    # the first probe's table (from the real logs of 2026-11-29): depth 8 reaches with ratio 1.66, 16+ do not train -> depth 8, premise not met
    first = {8: {0.01: _row([1, 1], [2.1e11] * 2, [0.28] * 2), 0.03: _row([1, 1], [1.15e11] * 2, [1.66] * 2), 0.1: _row([1, 1], [1.2e11] * 2, [2.1] * 2)},
             16: {lr: _row([0, 0], [6.9e11] * 2, [1e-4] * 2) for lr in (0.01, 0.03, 0.1)}, 24: {0.03: _row([0, 0], [9.9e11] * 2, [0.0] * 2)}}
    c = deep.choose_depth(first)
    assert c["depth"] == 8 and c["premise_met"] is False
    # an extended table with a weak-but-working depth between them picks it
    ext = {**first, 12: {0.03: _row([1, 1], [2.5e11] * 2, [0.04, 0.06])}, 14: {0.03: _row([1, 0], [2.5e11, 9e11], [0.001] * 2)}}
    c2 = deep.choose_depth(ext)
    assert c2["depth"] == 12 and c2["premise_met"] is True and c2["lr"] == 0.03


def test_replace_depth_keeps_the_first_choice(tmp_path, monkeypatch):
    rp = load_script("run_depth_probe")
    monkeypatch.setattr(deep, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x"])
    p = tmp_path / "configs" / "deep"
    p.mkdir(parents=True)
    (p / "depth.json").write_text(json.dumps(dict(depth=8, premise_met=False)))
    choice = dict(depth=12, lr=0.03, premise_met=True, outcome="CHOSEN", per_depth={12: dict(reaches=True, lr=0.03, ratio=0.05, ratio_ok=True)})
    table = {12: {0.03: {**_row([1, 1], [1e11, 1e11], [0.05, 0.05]), "final": [0.97, 0.97]}}}
    monkeypatch.setattr(rp, "build_table", lambda *a, **k: table)
    monkeypatch.setattr(rp.deep, "choose_depth", lambda t: choice)
    monkeypatch.setattr(rp.deep, "PROBE", {**deep.PROBE, "depths": (12,), "lrs": (0.03,)})
    monkeypatch.setattr(rp, "ensure_configs", lambda **k: None)
    out = tmp_path / "o"
    out.mkdir()
    base = ["run_depth_probe.py", "--analyze-only", "--out-dir", str(out)]
    monkeypatch.setattr(sys, "argv", base)
    rp.main()                                                                  # refuses without the flag
    assert json.load(open(p / "depth.json"))["depth"] == 8 and not (p / "depth_first_rule.json").exists()
    monkeypatch.setattr(sys, "argv", base + ["--replace-depth"])
    rp.main()
    new = json.load(open(p / "depth.json"))
    assert new["depth"] == 12 and new["amended_from"]["depth"] == 8 and json.load(open(p / "depth_first_rule.json"))["depth"] == 8
    rp.main()                                                                  # equal choice: nothing to write, no second replacement
    assert json.load(open(p / "depth.json"))["depth"] == 12


def test_grad_ratio_script_on_tuned_configs(fake_root, monkeypatch, tmp_path):
    gr = load_script("deep_grad_ratio")
    monkeypatch.setattr(deep, "ROOT", fake_root)
    for t in fake_root.glob("configs/tuned/*.yaml"):                    # small, fast networks for the test
        c = yaml.safe_load(t.read_text())
        t.write_text(yaml.safe_dump({**c, "batch_size": 32, "width": 24}))
    res = gr.ratios("c1", seeds=(1,), steps=40, data=_loaders())
    assert set(res) == {"A", "A2", "B", "D", "S"} and all(np.isfinite(r["ratio"][0]) for r in res.values())
    assert all(len(r["per_layer"]) == 8 for r in res.values())
