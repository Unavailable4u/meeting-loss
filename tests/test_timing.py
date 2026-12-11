import sys

import pytest

sys.path.insert(0, "scripts")
import analyze_timing as at  # noqa: E402
import time_to_target as tt  # noqa: E402


def rows(accs, step_t=1.0, step_f=10.0):
    return [dict(val_acc=a, train_time=step_t * (i + 1), time=step_t * (i + 1) + 0.5, flops=step_f * (i + 1)) for i, a in enumerate(accs)]


def test_score_reads_time_and_flops_at_the_crossing_evaluation():
    t, f, ok = at.score(rows([0.5, 0.96, 0.97, 0.975, 0.98]), 0.97)
    assert (t, f, ok) == (3.0, 30.0, True)


def test_score_charges_whole_run_on_a_miss():
    t, f, ok = at.score(rows([0.5, 0.96, 0.9, 0.97]), 0.97)       # only the last evaluation is at the target: not reached
    assert (t, f, ok) == (4.0, 40.0, False)


@pytest.mark.parametrize("chg,expected", [
    ({0.97: (-30, -40, -20), 0.975: (-25, -35, -15)}, "translates"),
    ({0.97: (-10, -20, -2), 0.975: (-12, -22, -1)}, "partial"),
    ({0.97: (-20, -40, 3), 0.975: (-20, -40, -2)}, "does not translate"),
    ({0.97: (5, -5, 15), 0.975: (-30, -40, -20)}, "does not translate"),
])
def test_rule(chg, expected):
    assert at.verdict(chg) == expected


def test_seed_range():
    assert tt.parse_seeds("4000-4003") == [4000, 4001, 4002, 4003]
    assert tt.parse_seeds("7") == [7]


def test_eval_time_is_subtracted_with_the_one_row_lag():
    # `time` of row i is read before row i's own evaluation, so it contains the evaluations of rows 0..i-1 only.
    class R(dict):
        pass
    log = [dict(time=10.0), dict(time=21.0), dict(time=32.0)]
    durs = [1.0, 1.0, 1.0]
    done = 0.0
    for row, d in zip(log, durs):
        row["train_time"] = row["time"] - done
        done += d
    assert [r["train_time"] for r in log] == [10.0, 20.0, 30.0]


def test_preloaded_loader_gives_the_batches_of_the_dataloader_over_several_epochs():
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(1030, 5, generator=g), torch.randint(0, 10, (1030,), generator=g)
    ref = DataLoader(TensorDataset(x, y), 128, shuffle=True, generator=torch.Generator().manual_seed(7), drop_last=True)
    mine = tt.PreloadedLoader(x, y, 128, seed=7)
    assert len(ref) == len(mine)
    for _ in range(3):
        A, B = list(ref), list(mine)               # whole epochs, as a training loop reads them
        assert len(A) == len(B)
        for (a, b), (c, d) in zip(A, B):
            assert torch.equal(a, c) and torch.equal(b, d)
    val = tt.PreloadedLoader(x, y, 500)
    assert [len(b[0]) for b in val] == [500, 500, 30] and len(val) == 3


def test_wide_verdicts():
    import analyze_wide as aw
    T = aw.TARGETS
    mk = lambda fl, rc, fin=0.6, fit=0.9: dict(n=4, final=fin, fit=fit, flops={t: fl for t in T}, reached={t: rc for t in T})
    res = dict(A=mk(100, 4), B=mk(80, 4), S30=mk(1000, 0, 0.17), R30=mk(300, 3, 0.62))
    v = aw.verdicts(res)
    assert v["premise"] == "met" and v["S30"] == "fails to reach" and v["B"] == "helps" and v["rows"] == pytest.approx(45.0)
    res["S30"] = mk(85, 4); res["B"] = mk(95, 4)
    v = aw.verdicts(res)
    assert v["S30"] == "works" and v["B"].startswith("does not help")


def test_noise_flip_and_verdicts():
    import torch
    import analyze_sbnoise as an
    import run_sbnoise as rn
    y = torch.randint(0, 10, (20000,))
    y2, flip = rn.flip_labels(y, 0.2, 3)
    assert abs(flip.float().mean().item() - 0.2) < 0.01 and bool((y2[flip] != y[flip]).all()) and bool((y2[~flip] == y[~flip]).all())
    assert torch.equal(rn.flip_labels(y, 0.2, 3)[0], y2) and not torch.equal(rn.flip_labels(y, 0.2, 4)[0], y2)
    assert an.noise_verdict(0.80, 0.90)[1] == "noise reproduces the failure" and an.noise_verdict(0.90, 0.91)[1] == "noise does not"
    assert an.noise_verdict(0.90, 0.94)[1] == "partial"
    T = an.CNN_TARGETS
    mk = lambda fl, rc: dict(flops={t: fl for t in T}, reached={t: rc for t in T})
    assert an.cnn_verdict(dict(A=mk(100, 4), SB2=mk(80, 4), SB1=mk(1000, 1)))== dict(SB2="works", SB1="fails to reach")


def test_rowloss_analysis_and_hook(monkeypatch):
    """D-046: the top-set, Jaccard, calibration and verdict rules; recording per-row losses does not change the run."""
    import numpy as np
    import yaml
    import run_rowloss
    import analyze_rowloss as ar
    import src.train as tr
    from time_to_target import preloaded_data

    v = np.arange(100, dtype=float)
    m = ar.top_mask(v)
    assert m.sum() == 30 and m[70:].all() and not m[:70].any()
    same = np.stack([v] * 10)
    st = ar.stability(same)
    assert st["jaccard"] == 1.0 and abs(st["spearman"] - 1.0) < 1e-12 and st["core_share"] == 0.3
    rng = np.random.default_rng(0)
    ind = np.stack([rng.permutation(5000).astype(float) for _ in range(6)])
    assert abs(ar.stability(ind)["jaccard"] - 0.176) < 0.01        # independence value 0.3 / 1.7
    flipped = np.zeros(100, bool)
    flipped[70:80] = True
    cal = ar.calibration(np.stack([v]), flipped)
    assert cal["recall"] == 1.0 and abs(cal["precision"] - 10 / 30) < 1e-12
    assert ar.stability_verdict(0.5) == "stable" and ar.stability_verdict(0.2999) == "seed-specific" and ar.stability_verdict(0.4) == "partly stable"
    assert ar.calibration_verdict(0.8) == "finds flipped rows" and ar.calibration_verdict(0.4999) == "does not" and ar.calibration_verdict(0.6) == "partly"
    assert ar.noise_verdict(0.05, 0.4) == "measure not valid" and ar.noise_verdict(0.0999, 0.6) == "mostly not noise-like"
    assert ar.noise_verdict(0.25, 0.6) == "noise-like" and ar.noise_verdict(0.15, 0.6) == "unclear"
    assert ar.suspects(-np.log(np.array([[0.04, 0.06]]))).tolist() == [True, False]
    cfg = yaml.safe_load(open(run_rowloss.REPO / run_rowloss.CONFIG))
    cfg.update(seed=5300, device="cpu", max_steps=100, eval_every=50)
    plain = tr.run(cfg, "cpu", data=preloaded_data(cfg))
    monkeypatch.setattr(run_rowloss, "CHECK_EVERY", 1)
    log, loss, steps, y, fl, _ = run_rowloss.run_one(cfg, 0.1)
    assert steps.tolist() == [50, 100] and loss.shape == (2, 45000) and 4000 < fl.sum() < 5000
    cfg0 = dict(cfg)
    log0, *_ = run_rowloss.run_one(cfg0, 0.0)
    assert [r["val_acc"] for r in log0] == [r["val_acc"] for r in plain]


def test_sb_model_factory_and_h2_rules():
    """D-047 / DR-044: run_sb builds the CNN only for dataset cifar10cnn; the h2 tag, its sweep arms and its margin verdicts."""
    import numpy as np
    import torch
    import src.sb as sb
    import src.sweep as sw
    import exploratory.setting as st
    from src.convnet import ConvNet
    from src.model import MeetNet

    assert isinstance(sb.sb_model({"dataset": "cifar10cnn", "conv_channels": 8}), ConvNet)
    assert sb.sb_model({"dataset": "cifar10cnn", "conv_channels": 16}).channels == 16
    mlp = sb.sb_model({"act": "relu"})
    assert isinstance(mlp, MeetNet) and [p.shape for p in mlp.parameters()] == [p.shape for p in MeetNet(arm="sb", act="relu", d_in=784).parameters()]
    # a short Selective-Backprop run on the CNN, on random tensors (batches of 32)
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(256, 3072, generator=g), torch.randint(0, 10, (256,), generator=g)
    loader = [(x[i:i + 32], y[i:i + 32]) for i in range(0, 256, 32)]
    cfg = dict(arm="sb", seed=1, act="relu", lr=1e-3, wd=1e-4, batch_size=32, max_steps=16, eval_every=8, lr_schedule="constant", low_lr_mult=1.0,
               sb_beta=1.0, sb_history=64, dataset="cifar10cnn", conv_channels=8, device="cpu", warmup_steps=0, lam_aux=0.3, aux_sched="const",
               aux_gamma=0.0, aux_lr_decay="none")
    log = sb.run_sb(cfg, "cpu", data=(loader, loader))
    assert log and log[-1]["flops"] > 0 and 0 <= log[-1]["val_acc"] <= 1
    # sweep arms and the tag
    assert sw.SWEEP_ARMS["c_sb"][1]["sb_beta"] == 2.0 and sw.SWEEP_ARMS["c_sb1"][1]["sb_beta"] == 1.0
    assert sw.arm_dataset("c_sb") == "cifar10cnn" and sw.SWEEP_ARMS["c_sb"][0] == "sb"
    spec = st.tag_spec("h2")
    assert spec["seeds"] == tuple(range(3200, 3210)) and spec["t_main"] == "t32" and spec["refs_from"] == "h1"
    assert set(st.groups_of("h2")) == {"SBT2", "SBT1"} and st.tuned_path("h2", "SBT1") == "configs/tuned/t32_c_sb1_two.yaml"
    # verdicts on synthetic scores: a group that is 30% cheaper everywhere HOLDS, one that never reaches FAILS TO REACH
    T = (0.63, 0.635)
    def grp(f, reached=True, final=0.62):
        n = 10
        base = np.linspace(0.9, 1.1, n) * 1e12
        return dict(seeds=list(range(n)), flops={t: list(base * f) for t in T}, steps={t: [1000] * n for t in T},
                    reached={t: [reached] * n for t in T}, final=[final] * n, readouts={}, name="x")
    scores = {"A": grp(1.0), "A2": grp(1.0), "S30": grp(1.0), "R30": grp(1.0), "SBT2": grp(0.7), "SBT1": grp(1.0, reached=False)}
    res = st.analyze_h2(scores, T, n_boot=200)
    assert res["variants"]["SBT2"]["verdict"] == "HOLDS" and res["primary"] == "HOLDS"
    assert res["variants"]["SBT1"]["verdict"] == "FAILS TO REACH"
    assert "primary group SBT2" in st.report_h2(scores, res)


def test_h3_post_hoc_group_and_trial_config(tmp_path):
    """D-048: the post-hoc tag h3 reuses the h2 analysis; the trial config comes from the sweep logs and is never overwritten."""
    import numpy as np
    import yaml
    import exploratory.setting as st
    import src.sweep as sw
    spec = st.tag_spec("h3")
    assert spec["seeds"] == tuple(range(3200, 3210)) and spec["refs_from"] == "h1" and spec["t_main"] == "t32"
    assert set(st.groups_of("h3")) == {"SBT2b"} and st.tuned_path("h3", "SBT2b") == "configs/tuned/t32_c_sb09_two.yaml"
    assert set(st.groups_of("h2")) == {"SBT2", "SBT1"}                      # h2 unchanged
    T = (0.63, 0.635)
    def grp(f, reached=True):
        n = 10
        base = np.linspace(0.9, 1.1, n) * 1e12
        return dict(seeds=list(range(n)), flops={t: list(base * f) for t in T}, steps={t: [1000] * n for t in T},
                    reached={t: [reached] * n for t in T}, final=[0.62] * n, readouts={}, name="x")
    scores = {"A": grp(1.0), "A2": grp(1.0), "S30": grp(1.0), "R30": grp(1.0), "SBT2b": grp(0.7)}
    res = st.analyze_h3(scores, T, n_boot=200)
    assert res["groups"] == ("SBT2b",) and res["primary"] == "HOLDS"
    text = st.report_h3(scores, res)
    assert "POST-HOC" in text and "primary group SBT2b" in text
    # the committed t32 sweep logs give trial 9's configuration; an existing file is not overwritten
    import subprocess, sys
    run = lambda: subprocess.run([sys.executable, "scripts/write_trial_config.py", "--tag", "t32", "--arm", "c_sb", "--trial", "9", "--label", "c_sb09",
                                  "--out-dir", str(tmp_path)], capture_output=True, text=True)
    r = run()
    assert r.returncode == 0, r.stderr
    cfg = yaml.safe_load(open(tmp_path / "t32_c_sb09_two.yaml"))
    assert cfg["arm"] == "sb" and cfg["dataset"] == "cifar10cnn" and abs(cfg["lr"] - 0.00430754) < 1e-9 and cfg["lr_schedule"] == "cosine"
    assert cfg["seed"] == 0 and cfg["max_steps"] == 3000 and cfg["stage"] == "final-t32-c_sb09-two"
    assert run().returncode != 0
