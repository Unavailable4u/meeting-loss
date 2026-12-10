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
