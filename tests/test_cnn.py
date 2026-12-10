"""Setting study 4 (docs/notes/setting-cifar-cnn.md, D-037, DR-033): a small plain CNN on CIFAR-10 images.

1. the network and its dispatch (test_convnet_*, test_make_model_*)
2. the hand-written selective backward pass equals autograd and is visible to the FLOP counter (test_selective_conv_*, test_flops_*)
3. training runs for every arm (test_arms_train_*)
4. the sweep arms, the probe and the plan of tag h1 with its rules (test_cnn_sweep_arms, test_probe_*, test_h1_*)
"""
import json
import pathlib
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from exploratory import setting as st
from src import datasets, sweep
from src.convnet import CONV_ARMS, ConvNet
from src.deepnet import make_model
from src.flops import flops_per_step
from src.model import MeetNet, compute_losses
from src.selective import selective_step
from src.train import build_optimizer, run

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scripts_loader import load_script  # noqa: E402
from test_cifar import _loaders, _score  # noqa: E402


def _grads(model):
    return [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]


def _batch(n=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3072, generator=g), torch.randint(0, 10, (n,), generator=g)


# ------------------------------------------------------------------ network
@pytest.mark.parametrize("arm", CONV_ARMS)
def test_convnet_shapes_and_attributes(arm):
    m = ConvNet(arm, channels=4)
    x, _ = _batch(5)
    h = m.low(x)
    assert h.shape == (5, 128) and m(x).shape == (5, 10) and m.up(h).shape == (5, 10)
    assert m.n_cls == 10 and m.arm == arm and m.act_kind == "relu"
    assert hasattr(m, "G") == (arm == "meet") and hasattr(m, "aux") == (arm == "deepsup")
    # every layer is registered once (through low and up) and the operation list uses exactly those modules
    ids = {id(mod) for _, mod in m.ops if mod is not None}
    assert ids <= {id(mod) for mod in m.modules()} and len(list(m.parameters())) == len({id(p) for p in m.parameters()})
    assert sum(p.numel() for p in ConvNet("base", channels=8).parameters()) == 303_898           # the "small CNN": 0.3 M parameters
    with pytest.raises(ValueError):
        ConvNet("sb")
    with pytest.raises(ValueError):
        ConvNet("base", act="gelu")


def test_convnet_reads_the_flattened_image_channel_first():
    torch.manual_seed(0)
    m = ConvNet("base", channels=4)
    img = torch.randn(3, 3, 32, 32)
    assert torch.allclose(m(img.flatten(1)), m.up(m.low[1:](img)))                    # low[0] only reshapes


def test_make_model_dispatch():
    assert isinstance(make_model(dict(arm="base", dataset="cifar10cnn")), ConvNet)
    assert make_model(dict(arm="base", dataset="cifar10cnn", conv_channels=4)).channels == 4 and make_model(dict(arm="base", dataset="cifar10cnn")).channels == 8
    assert make_model(dict(arm="base", dataset="cifar10cnn", act="tanh")).act_kind == "tanh"
    for ds in ("mnist", "fmnist", "cifar10"):                                          # every earlier path is the MLP
        assert type(make_model(dict(arm="base", dataset=ds))) is MeetNet
    assert type(make_model(dict(arm="base"))) is MeetNet
    assert datasets.input_dim({"dataset": "cifar10cnn"}) == 3072 and datasets.DATASETS["cifar10cnn"]["arch"] == "conv"
    assert datasets.targets_path("cifar10cnn").name == "cifar10cnn_targets.json"


# ------------------------------------------------------------------ selective backward
@pytest.mark.parametrize("act", ["relu", "tanh"])
@pytest.mark.parametrize("frac,mode", [(1.0, "top"), (0.25, "top"), (0.25, "random")])
def test_selective_conv_equals_autograd(act, frac, mode):
    torch.manual_seed(1)
    m = ConvNet("selective", channels=4, act=act)
    x, y = _batch(16)
    cfg = dict(sel_frac=frac, sel_warmup=0, sel_mode=mode, max_steps=10)
    for p in m.parameters():
        p.grad = None
    loss, k, idx = selective_step(m, x, y, cfg, 0)
    got = _grads(m)
    assert k == (16 if frac == 1.0 else 4) and (idx is None) == (frac == 1.0)
    assert np.isclose(float(loss.detach() if hasattr(loss, 'detach') else loss), float(F.cross_entropy(m(x), y).detach()), atol=1e-6)         # the loss returned is the full batch mean
    for p in m.parameters():
        p.grad = None
    rows = slice(None) if idx is None else idx
    (F.cross_entropy(m(x[rows]), y[rows], reduction="sum") / 16).backward()            # divided by the FULL batch size (sel_scale B)
    ref = _grads(m)
    assert len(got) == len(ref) == 12 and max(float((a - b).abs().max()) for a, b in zip(got, ref)) < 1e-6
    if mode == "top" and idx is not None:                                               # the rows are the highest-loss rows
        losses = F.cross_entropy(m(x), y, reduction="none")
        assert set(idx.tolist()) == set(torch.topk(losses, 4).indices.tolist())


def test_selective_conv_scale_k_and_warmup():
    torch.manual_seed(2)
    m = ConvNet("selective", channels=4)
    x, y = _batch(16)
    cfg = dict(sel_frac=0.25, sel_warmup=5, sel_mode="top", sel_scale="k", max_steps=10)
    _, k0, idx0 = selective_step(m, x, y, cfg, 0)                                      # inside the warm-up: every row
    assert k0 == 16 and idx0 is None
    for p in m.parameters():
        p.grad = None
    _, k, idx = selective_step(m, x, y, cfg, 6)
    got = _grads(m)
    for p in m.parameters():
        p.grad = None
    F.cross_entropy(m(x[idx]), y[idx]).backward()                                      # sel_scale k: the mean over the kept rows
    assert k == 4 and max(float((a - b).abs().max()) for a, b in zip(got, _grads(m))) < 1e-6


def test_flops_of_the_cnn_arms():
    x, y = _batch(32)
    def fl(arm, **kw):
        cfg = dict(arm=arm, lr=1e-3, wd=1e-4, max_steps=100, lr_schedule="cosine", **kw)
        m = ConvNet(arm, channels=4)
        opt, _ = build_optimizer(m, cfg)
        return flops_per_step(m, opt, (x, y), cfg)
    a = fl("base")
    s30, s50 = fl("selective", sel_frac=0.3, sel_warmup=0, sel_mode="top"), fl("selective", sel_frac=0.5, sel_warmup=0, sel_mode="top")
    assert 0.45 < s30 / a < 0.65 and s30 < s50 < a                                      # the backward of the unselected rows is really skipped
    assert fl("selective", sel_frac=1.0, sel_warmup=0, sel_mode="top") <= a * 1.01      # all rows kept: the cost of arm A
    assert fl("selective", sel_frac=0.3, sel_warmup=0, sel_mode="random") == s30        # the random control costs the same
    assert a < fl("meet", lam_meet=0.1, lam_inv=1.0, warmup_steps=10) and a <= fl("deepsup", lam_aux=0.3)


# ------------------------------------------------------------------ training
@pytest.mark.parametrize("arm,extra", [("base", {}), ("deepsup", dict(lam_aux=0.3, aux_gamma=0.0)),
                                       ("meet", dict(lam_meet=0.1, lam_inv=1.0, warmup_steps=20)),
                                       ("selective", dict(sel_frac=0.3, sel_warmup=0, sel_mode="top")),
                                       ("selective", dict(sel_frac=0.3, sel_warmup=0, sel_mode="random"))])
def test_arms_train_on_the_cnn(arm, extra, monkeypatch):
    import src.data as data
    monkeypatch.setattr(data, "get_data", lambda batch_size, seed, **kw: _loaders(n=256))
    cfg = dict(seed=0, batch_size=32, max_steps=30, eval_every=10, lr=1e-3, wd=1e-4, arm=arm, act="relu", dataset="cifar10cnn", conv_channels=4,
               lr_schedule="cosine", **extra)
    rows = run(cfg, "cpu")
    assert len(rows) == 3 and all(np.isfinite(r["val_acc"]) and r["flops"] > 0 for r in rows)


def test_cnn_learns_on_a_separable_task(monkeypatch):
    import src.data as data
    monkeypatch.setattr(data, "get_data", lambda batch_size, seed, **kw: _loaders(n=512))
    cfg = dict(seed=0, batch_size=32, max_steps=150, eval_every=50, lr=2e-3, wd=0.0, arm="base", act="relu", dataset="cifar10cnn", conv_channels=4)
    rows = run(cfg, "cpu")
    assert rows[-1]["val_acc"] > 0.5


# ------------------------------------------------------------------ sweep arms, probe
def test_cnn_sweep_arms():
    assert set(sweep.CNN_SWEEP_ARMS) == {"c_base", "c_deepsup", "c_meet", "c_sel30", "c_sb", "c_sb1"}   # c_sb, c_sb1: D-047
    for new, old in sweep.CNN_SWEEP_ARMS.items():
        arm, fixed, extra = sweep.SWEEP_ARMS[old]
        arm2, fixed2, extra2 = sweep.SWEEP_ARMS[new]
        assert (arm2, extra2) == (arm, extra) and fixed2 == {**fixed, "dataset": "cifar10cnn", "conv_channels": 8}
        assert sweep.arm_dataset(new) == "cifar10cnn"
        cfg = sweep.build_cfg(new, sweep.sample_trials(new, "t24", 1)[0], 24000, "t24")
        assert cfg["dataset"] == "cifar10cnn" and cfg["conv_channels"] == 8 and cfg["max_steps"] == sweep.SWEEP_STEPS
    assert not set(sweep.CNN_SWEEP_ARMS) & set(sweep.CIFAR_SWEEP_ARMS)


def test_probe_config_for_the_cnn():
    pd = load_script("probe_dataset")
    cfg = pd.probe_config("cifar10cnn")
    assert cfg["dataset"] == "cifar10cnn" and cfg["arm"] == "base" and cfg["stage"] == "probe-cifar10cnn"
    assert isinstance(make_model(cfg), ConvNet)


# ------------------------------------------------------------------ tag h1
@pytest.fixture
def h1_root(tmp_path, monkeypatch):
    (tmp_path / "configs" / "tuned").mkdir(parents=True)
    (tmp_path / "configs" / "datasets").mkdir(parents=True)
    (tmp_path / "configs" / "datasets" / "cifar10cnn_targets.json").write_text(json.dumps({"targets": [0.5, 0.505]}))
    for name, (kind, arm, _, _) in st.GROUPS_H1.items():
        if kind == "derived":
            continue
        t = st.tag_spec("h1")["t_second" if kind == "tuned2" else "t_main"]
        hp = dict(lr=1e-3, wd=1e-4, act="relu", lr_schedule="cosine")
        if arm == "c_meet":
            hp.update(lam_meet=0.1, lam_inv=1.0, warmup_steps=200)
        if arm == "c_deepsup":
            hp.update(lam_aux=0.3, aux_gamma=0.0)
        cfg = sweep.build_cfg(arm, hp, 24000, t)
        cfg.update(seed=0, stage=f"final-{t}-{arm}-two")
        (tmp_path / "configs" / "tuned" / f"{t}_{arm}_two.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(st, "ROOT", tmp_path)
    return tmp_path


def test_h1_plan_and_configs(h1_root):
    specs = st.group_specs("h1")
    assert [s["name"] for s in specs] == ["A", "A2", "B", "D", "S30", "S50", "R30"] and len(specs) * 10 == 70
    assert {s["seeds"] for s in specs} == {tuple(range(3200, 3210))}
    c = {s["name"]: st.build_config(s, "h1") for s in specs}
    assert all(v["dataset"] == "cifar10cnn" and v["conv_channels"] == 8 for v in c.values())
    assert [c[n]["arm"] for n in ("A", "A2", "B", "D", "S30", "S50", "R30")] == ["base", "base", "deepsup", "meet", "selective", "selective", "selective"]
    assert (c["S30"]["sel_frac"], c["S30"]["sel_warmup"], c["S30"]["sel_mode"]) == (0.3, 0, "top") and c["S50"]["sel_frac"] == 0.5
    assert (c["R30"]["sel_frac"], c["R30"]["sel_mode"]) == (0.3, "random")
    for k in ("lr", "wd", "act", "lr_schedule"):
        assert c["S30"][k] == c["S50"][k] == c["R30"][k] == c["A"][k]
    assert st.tuned_path("h1", "A2") == "configs/tuned/t25_c_base_two.yaml" and st.tuned_path("h1", "D") == "configs/tuned/t24_c_meet_two.yaml"
    assert st.targets_of("h1") == (0.5, 0.505) and len({v["stage"] for v in c.values()}) == 7 and c["A"]["stage"] == "set-h1-A"
    assert len(st.group_specs("g1")) == 11 and len(st.group_specs("g2")) == 4 and len(st.group_specs("f1")) == 13      # the other tags are unchanged


def test_h1_seeds_are_new():
    from exploratory import deep
    mine = set(st.TAGS["h1"]["seeds"])
    used = (set(st.TAGS["f1"]["seeds"]) | set(st.TAGS["g1"]["seeds"]) | set(deep.TAGS["c1"]["seeds"]) | set(range(2700, 2720)) | set(range(0, 100))
            | {3000, 3001, 3002, 3100, 3101})                                          # the probe seeds of the datasets and of check C
    assert not mine & used


def test_h1_analysis_rules():
    rng = np.random.default_rng(0)
    tg = (0.5, 0.505)
    means = dict(A=100, A2=96, B=70, D=120, S30=55, S50=80, R30=90)
    sc = {n: _score(rng, m, tg) for n, m in means.items()}
    sc["S50"] = _score(rng, 80, tg, reach=6)                                          # a gain bought with misses is not a gain
    sc["R30"] = _score(rng, 90, tg, reach=3, acc=0.45)
    res = st.analyze(sc, tg, n_boot=300, tag="h1")
    v = {n: q["verdict"] for n, q in res["margin"].items()}
    assert list(v) == ["S30", "S50", "R30", "D", "B"] and res["primary"] == "S30" and not res["void"] and res["mn"] is None
    assert v["S30"] == "HOLDS" and v["B"] == "HELPS" and v["S50"] == "INCONCLUSIVE" and v["R30"] == "FAILS TO REACH" and v["D"] == "NO HELP"
    assert res["rows"]["verdict"] == "LOSS SELECTION HELPS" and "s20_vs_sbt" not in res
    text = st.report(sc, res, "h1")
    assert "S30 against A:" in text and "selection or rows: R30 minus S30" in text and "dataset cifar10cnn" in text and "Study 1b" not in text
    sc["A"] = _score(rng, 100, tg, reach=4)
    assert st.analyze(sc, tg, n_boot=100, tag="h1")["void"]
    # the earlier tags are unchanged: g1 has no rows reading and f1 still has its Study 1b groups (tests/test_cifar.py, tests/test_setting.py)
    assert "rows" not in st.TAGS["g1"] and not st.TAGS["f1"].get("rows") and st.TAGS["g1"]["margin"] == ("S30", "S50", "TS30", "D", "B")


def test_h1_runner_end_to_end_on_a_tiny_run(h1_root, tmp_path, monkeypatch):
    import src.data as data
    rs = load_script("run_setting")
    monkeypatch.setattr(rs.st, "ROOT", h1_root)
    monkeypatch.setattr(data, "get_data", lambda batch_size, seed, **kw: _loaders(n=256))
    from src.final import run_final_job
    runner = lambda cfg, dev: run({**cfg, "max_steps": 30, "eval_every": 10, "batch_size": 32, "conv_channels": 4}, dev)
    specs = st.group_specs("h1", seeds=(1, 2))
    rs.ensure_configs("h1", specs, write=True)
    out = tmp_path / "out"
    jobs = rs.make_jobs("h1", specs, out)
    assert len(jobs) == 14
    for job in jobs:
        assert run_final_job(job, "cpu", runner=runner) == "done"
    monkeypatch.chdir(tmp_path)
    rs.analyze("h1", out, specs)
    text = (tmp_path / "results" / "processed" / "setting_h1.csv").read_text()
    assert text.startswith("group,") and "R30" in text and "acc_vs_A_pts" in text and "D," in text
