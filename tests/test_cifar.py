"""Setting study 3 (docs/notes/setting-cifar-mlp.md, D-035, DR-031): CIFAR-10 on flattened pixels.

1. the input size follows the dataset and is 784 for every earlier config (test_input_dim_*, test_models_*)
2. the CIFAR-10 loader: split 45,000 / 5,000, channel-wise normalisation, 3,072 values per image (test_get_data_cifar10)
3. the sweep arms `g_*` equal their MNIST arms plus `dataset: cifar10` (test_cifar_sweep_arms)
4. every arm trains on 3,072-dimensional inputs, selective backward and Selective-Backprop included (test_arms_train_on_3072_inputs)
5. the plan of tag g1, its derived configs and its rules (test_g1_*)
"""
import json
import pathlib
import sys

import numpy as np
import pytest
import yaml
from torch.utils.data import DataLoader, TensorDataset

from exploratory import setting as st
from src import datasets, sweep
from src.deepnet import make_model
from src.train import run

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scripts_loader import load_script  # noqa: E402


def _loaders(d=3072, n=512, seed=0):
    import torch
    g = torch.Generator().manual_seed(seed)
    proto = torch.randn(10, d, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    x = proto[y] + 2.0 * torch.randn(n, d, generator=g)
    return (DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed), drop_last=True),
            DataLoader(TensorDataset(x[:128], y[:128]), batch_size=128))


def test_input_dim_follows_the_dataset():
    assert datasets.input_dim({}) == 784 and datasets.input_dim({"dataset": "mnist"}) == 784
    assert datasets.input_dim({"dataset": "fmnist"}) == 784 and datasets.input_dim({"dataset": "cifar10"}) == 3072
    with pytest.raises(ValueError):
        datasets.input_dim({"dataset": "cifar"})
    assert datasets.DATASETS["cifar10"]["mean"] == (0.4914, 0.4822, 0.4465) and datasets.DATASETS["cifar10"]["std"] == (0.2470, 0.2435, 0.2616)


@pytest.mark.parametrize("arm", ["base", "deepsup", "meet", "selective", "mn_match", "mn_fwd", "mn_table", "shallow"])
def test_models_take_the_dataset_input_size(arm):
    first = lambda m: max((p for p in m.parameters() if p.dim() == 2), key=lambda p: p.shape[1])      # the first layer has the widest input
    assert first(make_model(dict(arm=arm, act="relu"))).shape[1] == 784                              # earlier configs: unchanged
    assert first(make_model(dict(arm=arm, act="relu", dataset="fmnist"))).shape[1] == 784
    assert first(make_model(dict(arm=arm, act="relu", dataset="cifar10"))).shape[1] == 3072
    assert (arm not in ("base", "meet", "deepsup", "mn_fwd") or first(make_model(dict(arm=arm, act="relu", dataset="cifar10", depth=6, width=32))).shape[1] == 3072)


def test_get_data_cifar10(monkeypatch, tmp_path):
    """No download: a stub stands in for torchvision's CIFAR10 and applies the transform to a real RGB image."""
    import torch
    from PIL import Image
    from torchvision import datasets as tvd
    from src import data

    class Stub(torch.utils.data.Dataset):
        def __init__(self, root, train, download, transform):
            self.tfm = transform

        def __len__(self):
            return 50000

        def __getitem__(self, i):
            return self.tfm(Image.new("RGB", (32, 32), (120, 110, 100))), i % 10

    monkeypatch.setattr(tvd, "CIFAR10", Stub, raising=False)
    tr, va = data.get_data(128, 0, root=str(tmp_path), dataset="cifar10")
    assert len(tr.dataset) == 45000 and len(va.dataset) == 5000
    x, _ = tr.dataset[0]
    assert x.shape == (3072,)
    # the split is fixed by D-008 (generator seed 0): the same for every run seed
    tr2, va2 = data.get_data(128, 7, root=str(tmp_path), dataset="cifar10")
    assert list(va.dataset.indices) == list(va2.dataset.indices)
    # channel-wise normalisation: a constant image has three distinct channel values
    x3 = x.view(3, 32, 32)
    assert not np.isclose(float(x3[0, 0, 0]), float(x3[1, 0, 0])) and np.isclose(float(x3[0, 0, 0]), (120 / 255 - 0.4914) / 0.2470, atol=1e-4)


def test_cifar_sweep_arms():
    assert set(sweep.CIFAR_SWEEP_ARMS) <= set(sweep.SWEEP_ARMS)
    for new, old in sweep.CIFAR_SWEEP_ARMS.items():
        arm, fixed, extra = sweep.SWEEP_ARMS[old]
        arm2, fixed2, extra2 = sweep.SWEEP_ARMS[new]
        assert (arm2, extra2) == (arm, extra) and fixed2 == {**fixed, "dataset": "cifar10"}
        assert sweep.arm_dataset(new) == "cifar10"
        cfg = sweep.build_cfg(new, sweep.sample_trials(new, "t22", 1)[0], 22000, "t22")
        assert cfg["dataset"] == "cifar10" and cfg["max_steps"] == sweep.SWEEP_STEPS
        assert sweep.sample_trials(new, "t22", 3) != sweep.sample_trials(old, "t22", 3)
    assert sweep.expected_steps(list(sweep.CIFAR_SWEEP_ARMS)) == 3000
    assert sweep.SWEEP_ARMS["g_sel30"][1] == dict(sel_frac=0.3, sel_warmup=0, sel_mode="top", dataset="cifar10")
    assert sweep.SWEEP_ARMS["selective30w0"][1] == dict(sel_frac=0.3, sel_warmup=0, sel_mode="top")          # an MNIST arm of its own, others unchanged
    assert sweep.SWEEP_ARMS["selective30"][1]["sel_warmup"] == 100


@pytest.mark.parametrize("arm,extra", [("base", {}), ("deepsup", dict(lam_aux=0.3, aux_gamma=0.0)), ("meet", dict(lam_meet=0.1, lam_inv=1.0, warmup_steps=20)),
                                       ("selective", dict(sel_frac=0.3, sel_warmup=0, sel_mode="top")), ("shallow", dict(mn_k=1)),
                                       ("mn_match", dict(mn_k=1, mn_scale=12.0)), ("mn_fwd", dict(mn_k=1, mn_scale=12.0))])
def test_arms_train_on_3072_inputs(arm, extra, monkeypatch):
    import src.data as data
    monkeypatch.setattr(data, "get_data", lambda batch_size, seed, **kw: _loaders())
    cfg = dict(seed=0, batch_size=32, max_steps=40, eval_every=10, lr=1e-3, wd=1e-4, arm=arm, act="relu", dataset="cifar10", lr_schedule="cosine", **extra)
    rows = run(cfg, "cpu")
    assert rows and all(np.isfinite(r["val_acc"]) for r in rows if "val_acc" in r)


def test_selective_backprop_trains_on_3072_inputs(monkeypatch):
    import src.data as data
    from src import sb
    monkeypatch.setattr(data, "get_data", lambda batch_size, seed, **kw: _loaders())
    cfg = dict(seed=0, batch_size=32, max_steps=30, eval_every=10, lr=1e-3, wd=1e-4, arm="sb", act="relu", dataset="cifar10", sb_beta=2.0,
               sb_history=64, sb_prime_steps=5)
    rows = sb.run_sb(cfg, "cpu")
    assert rows and rows[-1]["flops"] > 0


# ------------------------------------------------------------------ tag g1
@pytest.fixture
def g1_root(tmp_path, monkeypatch):
    (tmp_path / "configs" / "tuned").mkdir(parents=True)
    (tmp_path / "configs" / "datasets").mkdir(parents=True)
    (tmp_path / "configs" / "datasets" / "cifar10_targets.json").write_text(json.dumps({"targets": [0.5, 0.505]}))
    for name, (kind, arm, _, _) in st.GROUPS_G1.items():
        t = st.tag_spec("g1")["t_second" if kind == "tuned2" else "t_main"]
        hp = dict(lr=1e-3, wd=1e-4, act="relu", lr_schedule="cosine", **({} if arm in ("g_base", "g_shallow", "g_sb", "g_sel30") else {"mn_scale": 12.0}))
        if arm == "g_meet":
            hp.update(lam_meet=0.1, lam_inv=1.0, warmup_steps=200)
        if arm == "g_deepsup":
            hp.update(lam_aux=0.3, aux_gamma=0.0)
        cfg = sweep.build_cfg(arm, hp, 22000, t)
        cfg.update(seed=0, stage=f"final-{t}-{arm}-two")
        (tmp_path / "configs" / "tuned" / f"{t}_{arm}_two.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(st, "ROOT", tmp_path)
    return tmp_path


def test_g1_plan_and_configs(g1_root):
    specs = st.group_specs("g1")
    assert [s["name"] for s in specs] == ["A", "A2", "S", "S30", "S50", "TS30", "SBT", "D", "B", "M1m", "M1f"] and len(specs) * 10 == 110
    assert {s["seeds"] for s in specs} == {tuple(range(2900, 2910))}
    c = {s["name"]: st.build_config(s, "g1") for s in specs}
    assert all(v["dataset"] == "cifar10" for v in c.values())
    assert c["A"]["arm"] == "base" and c["SBT"]["arm"] == "sb" and c["TS30"]["arm"] == "selective" and c["M1f"]["arm"] == "mn_fwd"
    assert (c["S30"]["sel_frac"], c["S30"]["sel_warmup"], c["S30"]["sel_mode"]) == (0.3, 0, "top") and c["S50"]["sel_frac"] == 0.5
    for k in ("lr", "wd", "act", "lr_schedule"):
        assert c["S30"][k] == c["S50"][k] == c["A"][k]                                    # A's hyperparameters, nothing else
    assert st.tuned_path("g1", "TS30") == "configs/tuned/t22_g_sel30_two.yaml" and st.tuned_path("g1", "A2") == "configs/tuned/t23_g_base_two.yaml"
    assert len({v["stage"] for v in c.values()}) == 11 and c["A"]["stage"] == "set-g1-A"
    assert st.targets_of("g1") == (0.5, 0.505)
    # f1 and f2 are unchanged
    assert len(st.group_specs("f1")) == 13 and [s["name"] for s in st.group_specs("f2")][0] == "S30"


def test_g1_seeds_are_new():
    from exploratory import deep
    mine = set(st.TAGS["g1"]["seeds"])
    used = set(st.TAGS["f1"]["seeds"]) | set(deep.TAGS["c1"]["seeds"]) | set(range(2700, 2720)) | set(range(0, 100))
    assert not mine & used


def _score(rng, mean_flops, tg, acc=0.5, reach=10):
    f = rng.normal(mean_flops, mean_flops * 0.01, 10)
    return dict(seeds=list(range(10)), flops={t: list(f) for t in tg}, steps={t: [1000] * 10 for t in tg},
                reached={t: [i < reach for i in range(10)] for t in tg}, final=[acc + 0.001 * rng.normal() for _ in range(10)], readouts={})


def test_g1_analysis_rules():
    rng = np.random.default_rng(0)
    tg = (0.5, 0.505)
    means = dict(A=100, A2=96, S=80, S30=55, S50=70, TS30=50, SBT=90, D=130, B=98, M1m=105, M1f=120)
    sc = {n: _score(rng, m, tg) for n, m in means.items()}
    sc["S50"] = _score(rng, 70, tg, reach=6)                                         # a gain bought with misses is not a gain
    sc["B"] = _score(rng, 98, tg, reach=3)                                           # fewer than 5 of 10 reach the low target
    res = st.analyze(sc, tg, n_boot=300, tag="g1")
    v = {n: q["verdict"] for n, q in res["margin"].items()}
    assert list(v) == ["S30", "S50", "TS30", "D", "B"] and res["primary"] == "S30" and not res["void"]
    assert v["S30"] == "HOLDS" and v["TS30"] == "HOLDS" and v["S50"] == "INCONCLUSIVE" and v["D"] == "NO HELP" and v["B"] == "FAILS TO REACH"
    assert res["s20_vs_sbt"]["verdict"] in ("HOLDS", "INCONCLUSIVE") and set(res["mn"]["groups"]) == {"M1m", "M1f"}
    assert all("acc_vs_a" in q for q in res["margin"].values())
    text = st.report(sc, res, "g1")
    assert "S30 against A:" in text and "S30 against SBT:" in text and "accuracy" in text and "dataset cifar10" in text
    # A that fails to reach the low target voids the comparison
    sc["A"] = _score(rng, 100, tg, reach=4)
    res2 = st.analyze(sc, tg, n_boot=100, tag="g1")
    assert res2["void"] and all(q["verdict"].startswith(("VOID", "FAILS")) or q["verdict"] == "VOID (A fails to reach)" for q in res2["margin"].values())
    assert "VOID" in st.report(sc, res2, "g1")


def test_f1_analysis_is_unchanged_by_the_g1_machinery():
    rng = np.random.default_rng(0)
    tg = (0.88, 0.885)
    sc = {n: _score(rng, m, tg, acc=0.89) for n, m in dict(A=100, A2=95, S=80, S20=50, SBT=60, D=120, B=105, M1m=110, M1f=130, M1t=105, M2m=100, M3m=100, M3f=110).items()}
    res = st.analyze(sc, tg, n_boot=200)
    assert list(res["margin"]) == ["S20", "D", "B"] and "acc_vs_a" not in res["margin"]["S20"] and res["margin"]["S20"]["verdict"] == "HOLDS"
    assert "S20 against SBT:" in st.report(sc, res, "f1")


def test_g1_runner_end_to_end_on_a_tiny_run(g1_root, tmp_path, monkeypatch):
    import src.data as data
    rs = load_script("run_setting")
    monkeypatch.setattr(rs.st, "ROOT", g1_root)
    monkeypatch.setattr(data, "get_data", lambda batch_size, seed, **kw: _loaders())
    from src.final import run_final_job
    runner = lambda cfg, dev: run({**cfg, "max_steps": 60, "eval_every": 10, "batch_size": 32, "sb_history": 64, "sb_prime_steps": 10}, dev)
    specs = st.group_specs("g1", seeds=(1, 2))
    rs.ensure_configs("g1", specs, write=True)
    out = tmp_path / "out"
    jobs = rs.make_jobs("g1", specs, out)
    assert len(jobs) == 22
    for job in jobs:
        assert run_final_job(job, "cpu", runner=runner) == "done"
    monkeypatch.chdir(tmp_path)
    rs.analyze("g1", out, specs)
    text = (tmp_path / "results" / "processed" / "setting_g1.csv").read_text()
    assert text.startswith("group,") and "TS30" in text and "acc_vs_A_pts" in text and "M1f" in text


# ------------------------------------------------------------------ tag g2 (setting study 3b, D-036)
def test_g2_plan_and_configs(g1_root):
    specs = st.group_specs("g2")
    assert [s["name"] for s in specs] == ["S20w0", "S30w100", "R30", "S70"] and len(specs) * 10 == 40
    assert {s["seeds"] for s in specs} == {tuple(range(2900, 2910))} and st.tag_spec("g2")["seeds"] == st.tag_spec("g1")["seeds"]
    c = {s["name"]: st.build_config(s, "g2") for s in specs}
    assert all(v["arm"] == "selective" and v["dataset"] == "cifar10" for v in c.values())
    assert (c["S20w0"]["sel_frac"], c["S20w0"]["sel_warmup"], c["S20w0"]["sel_mode"]) == (0.2, 0, "top")
    assert (c["S30w100"]["sel_frac"], c["S30w100"]["sel_warmup"]) == (0.3, 100)
    assert (c["R30"]["sel_frac"], c["R30"]["sel_warmup"], c["R30"]["sel_mode"]) == (0.3, 0, "random")
    assert (c["S70"]["sel_frac"], c["S70"]["sel_mode"]) == (0.7, "top")
    a = st.build_config({"name": "A", "seeds": (1,)}, "g1")
    for v in c.values():                                                                # A's hyperparameters, nothing else
        for k in ("lr", "wd", "act", "lr_schedule"):
            assert v[k] == a[k]
    assert len({v["stage"] for v in c.values()}) == 4 and c["R30"]["stage"] == "set-g2-R30" and st.config_path("g2", "R30").name == "g2_R30.yaml"
    assert st.tuned_path("g2", "S70") == "configs/tuned/t22_g_base_two.yaml" and st.targets_of("g2") == (0.5, 0.505)
    assert len(st.group_specs("g1")) == 11                                              # g1 unchanged


def _g2_scores(rng, tg, means, reach=None, acc=None):
    reach, acc = reach or {}, acc or {}
    out = {}
    for n, m in means.items():
        g = _score(rng, m, tg, acc=acc.get(n, 0.54), reach=reach.get(n, 10))
        out[n] = g
    return out


def test_g2_analysis_readings():
    rng = np.random.default_rng(2)
    tg = (0.5, 0.505)
    base = dict(A=100, A2=97, S30=100, S50=100, S20w0=100, S30w100=100, R30=100, S70=100)
    # nothing works: every variant reaches little and ends low; random rows end above loss-selected rows
    sc = _g2_scores(rng, tg, base, reach=dict(S20w0=0, S30w100=0, R30=2, S70=3, S30=0, S50=0),
                    acc=dict(A=0.54, A2=0.54, S30=0.34, S50=0.47, S20w0=0.30, S30w100=0.36, R30=0.40, S70=0.50))
    res = st.analyze_g2(sc, tg, n_boot=300)
    v = {n: q["verdict"] for n, q in res["variants"].items()}
    assert list(v) == ["S20w0", "S30w100", "R30", "S70"] and v["S20w0"] == "FAILS TO REACH" and v["S70"] == "FAILS TO REACH"
    assert res["selective"] == "NO SELECTIVE VARIANT HOLDS" and res["rows"]["verdict"] == "LOSS SELECTION LOWERS ACCURACY"
    assert res["trend"]["verdict"] == "MONOTONE IN THE FRACTION" and not res["void"]   # S20w0 0.30 < S30 0.34 < S50 0.47 < S70 0.50 < A 0.54
    sc_b = _g2_scores(rng, tg, base, acc=dict(A=0.54, A2=0.54, S30=0.34, S50=0.47, S20w0=0.40, S30w100=0.36, R30=0.40, S70=0.50))
    assert st.analyze_g2(sc_b, tg, n_boot=100)["trend"]["verdict"] == "NOT MONOTONE"      # S20w0 above S30


def test_g2_trend_and_holds():
    rng = np.random.default_rng(3)
    tg = (0.5, 0.505)
    base = dict(A=100, A2=97, S30=100, S50=100, S20w0=100, S30w100=100, R30=100, S70=55)
    sc = _g2_scores(rng, tg, base, acc=dict(A=0.54, A2=0.54, S30=0.34, S50=0.47, S20w0=0.30, S30w100=0.36, R30=0.34, S70=0.535))
    res = st.analyze_g2(sc, tg, n_boot=300)
    assert res["variants"]["S70"]["verdict"] == "HOLDS" and res["selective"] == "ANY SELECTIVE VARIANT HOLDS: S70"
    assert res["trend"]["verdict"] == "MONOTONE IN THE FRACTION" and res["rows"]["verdict"] == "FEWER ROWS, NOT SELECTION"
    # random rows alone holding is named as such; loss selection helps when random rows end lower
    sc2 = _g2_scores(rng, tg, {**base, "S70": 100, "R30": 50}, acc=dict(A=0.54, A2=0.54, S30=0.45, S50=0.47, S20w0=0.30, S30w100=0.36, R30=0.34, S70=0.5))
    r2 = st.analyze_g2(sc2, tg, n_boot=300)
    assert r2["selective"] == "RANDOM ROWS HOLD (R30 alone)" and r2["rows"]["verdict"] == "LOSS SELECTION HELPS"
    # A that fails to reach voids the comparison
    sc3 = _g2_scores(rng, tg, base, reach=dict(A=4))
    r3 = st.analyze_g2(sc3, tg, n_boot=100)
    assert r3["void"] and all(q["verdict"] == "VOID (A fails to reach)" for q in r3["variants"].values())
    text = st.report_g2(sc, res, "g2")
    assert "S70" in text and "selection or rows: R30 minus S30" in text and "trend (mean final accuracy" in text and "tag g2" in text


def test_g2_runner_end_to_end_on_a_tiny_run(g1_root, tmp_path, monkeypatch):
    import src.data as data
    rs = load_script("run_setting")
    monkeypatch.setattr(rs.st, "ROOT", g1_root)
    monkeypatch.setattr(data, "get_data", lambda batch_size, seed, **kw: _loaders())
    from src.final import run_final_job
    runner = lambda cfg, dev: run({**cfg, "max_steps": 60, "eval_every": 10, "batch_size": 32, "sb_history": 64, "sb_prime_steps": 10}, dev)
    seeds = (1, 2)
    g1_specs = [s for s in st.group_specs("g1", seeds=seeds) if s["name"] in st.G2_REFS]
    rs.ensure_configs("g1", g1_specs, write=True)
    out1, out2 = tmp_path / "g1", tmp_path / "g2"
    for job in rs.make_jobs("g1", g1_specs, out1):
        assert run_final_job(job, "cpu", runner=runner) == "done"
    specs = st.group_specs("g2", seeds=seeds)
    rs.ensure_configs("g2", specs, write=True)
    jobs = rs.make_jobs("g2", specs, out2)
    assert len(jobs) == 8 and jobs[0].group == "S20w0"
    for job in jobs:
        assert run_final_job(job, "cpu", runner=runner) == "done"
    monkeypatch.chdir(tmp_path)
    rs.analyze("g2", out2, specs, refs_dir=out1)
    text = (tmp_path / "results" / "processed" / "setting_g2.csv").read_text()
    assert text.startswith("group,") and "R30" in text and "S70" in text
