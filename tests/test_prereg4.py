"""Machinery for prereg-v4 (decision D-034): derived configs, the plan, the analysis of H11, H12 and H13 (reach condition, accuracy
non-inferiority), the provenance report, the loader, and the runner's dry run. Written before the lock; no torch needed."""
import json
import pathlib
import sys

import numpy as np
import pytest
import yaml

from src import final, prereg4

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scripts_loader import load_script  # noqa: E402

PLAN = REPO / "configs" / "prereg_v4_plan.yaml"
SEEDS = list(range(2700, 2720))
T = prereg4.TARGETS


# ----------------------------------------------------------------------------- constants, derived configs, the committed plan
def test_constants_are_as_decided_and_targets_match_the_probe():
    assert prereg4.ALPHA == pytest.approx(0.05 / 3) and prereg4.N_HYPOTHESES == 3
    assert prereg4.MARGINS == {"H11": 15.0, "H12": 10.0, "H13": 15.0}
    assert prereg4.REFERENCES == {"H11": "A", "H12": "S", "H13": "SBT"} and prereg4.PRIMARY == "S30"
    assert prereg4.REACH_MIN == 0.8 and prereg4.ACC_TOL_PTS == 0.3 and T == (0.885, 0.89)
    prereg4.check_targets(REPO)                                  # configs/datasets/fmnist_targets.json says the same
    assert json.load(open(REPO / "configs" / "datasets" / "fmnist_targets.json"))["targets"] == list(T)


def test_check_targets_refuses_other_targets(tmp_path):
    (tmp_path / "configs" / "datasets").mkdir(parents=True)
    (tmp_path / "configs" / "datasets" / "fmnist_targets.json").write_text(json.dumps({"targets": [0.88, 0.885]}))
    with pytest.raises(ValueError, match="written for"):
        prereg4.check_targets(tmp_path)


def test_derived_configs_are_arm_a_with_only_the_selective_keys_changed():
    a = yaml.safe_load(open(REPO / prereg4.A_CONFIG))
    expect = {"S30": (0.3, 0, "top"), "S50": (0.5, 0, "top"), "S20": (0.2, 0, "top")}
    assert set(prereg4.DERIVED) == set(expect)
    for name, (frac, warm, mode) in expect.items():
        want = prereg4.derive_config(name)
        assert yaml.safe_load(open(REPO / "configs" / "prereg_v4" / f"{name}.yaml")) == want
        assert {k for k in set(a) | set(want) if a.get(k) != want.get(k)} <= {"stage", "arm", "sel_frac", "sel_warmup", "sel_mode"}, name   # the template already holds sel_frac 0.3 / top
        assert want["arm"] == "selective" and (want["sel_frac"], want["sel_warmup"], want["sel_mode"]) == (frac, warm, mode)
        assert want["stage"] == f"prereg4-{name}" and want["max_steps"] == 3000 and want["dataset"] == "fmnist"
    with pytest.raises(ValueError):
        prereg4.derive_config("S99")
    # the confirmed arm is the f2 arm S30 of setting study 2: same keys and values
    from exploratory import setting
    f2 = setting.GROUPS_F2["S30"][3]
    assert (f2["sel_frac"], f2["sel_warmup"], f2["sel_mode"]) == (0.3, 0, "top")


def test_committed_plan_matches_d034():
    groups = final.load_plan(PLAN)
    meta = final.plan_meta(PLAN)
    assert meta["lock_tag"] == "prereg-v4" and meta["out_dir"] == "results/raw/prereg_v4" and meta["seed_block"] == [2700, 2719]
    assert meta["shift_rule"] == "max_gain" and meta["horizon_steps"] == 3000
    by = {g["name"]: g for g in groups}
    assert set(by) == {"A", "S30", "S", "SBT", "A2", "S50", "S20"}
    assert all(g["seeds"] == SEEDS and g["horizon"] == 3000 for g in groups) and sum(len(g["seeds"]) for g in groups) == 140
    assert {n: g["role"] for n, g in by.items()} == dict(A="reference", S30="primary", S="control", SBT="control", A2="shift", S50="descriptive", S20="descriptive")
    assert all(g["cfg"]["dataset"] == "fmnist" for g in groups)
    assert len({(g["cfg"]["stage"], g["cfg"]["arm"]) for g in groups}) == 7                    # no two groups share a log name
    assert by["A"]["cfg"] == yaml.safe_load(open(REPO / "configs/tuned/t17_f_base_two.yaml"))
    # the lock names the files one by one: the tuning of other studies (configs/tuned/t20_*) must not break it
    assert "configs/tuned" not in meta["locked_paths"] and "src" in meta["locked_paths"] and "configs/prereg_v4" in meta["locked_paths"]
    for p in meta["locked_paths"]:
        assert (REPO / p).exists() or p in ("docs/HYPOTHESES.md", "docs/METHOD.md"), p


def test_seeds_are_fresh():
    from exploratory import deep, meetnet, oracle, setting
    used = set(meetnet.TAGS["mn1"]["seeds"]) | set(setting.TAGS["f1"]["seeds"]) | set(setting.TAGS["f2"]["seeds"]) | set(range(1300, 1320)) | set(range(2300, 2320)) | set(range(0, 100))
    used |= set(deep.TAGS["c1"]["seeds"]) | set(deep.PROBE["seeds"])
    for t in oracle.TAGS.values():
        for seeds in t["seeds"].values():
            used |= set(seeds)
    assert not used & set(SEEDS)


# ----------------------------------------------------------------------------- the analysis
def _scores(means, spread=0.01, n=20, reach=None, acc=None, seed=0):
    rng = np.random.default_rng(seed)
    reach, acc = reach or {}, acc or {}
    out = {}
    base = {g: rng.normal(1.0, spread, n) for g in means}               # per-seed noise shared across groups is not needed for the checks
    common = rng.normal(1.0, 0.05, n)                                    # a shared seed effect, so the paired bootstrap has something to pair
    for g, m in means.items():
        out[g] = {}
        k = reach.get(g, n)
        for i, s in enumerate(SEEDS[:n]):
            f = m * common[i] * base[g][i]
            out[g][s] = {t: dict(score=f, reached=i < k, steps=1000, flops=f) for t in T}
            out[g][s]["final"] = acc.get(g, 0.895) + 0.0005 * rng.normal()
    return out


ROLES = dict(A="reference", S30="primary", S="control", SBT="control", A2="shift", S50="descriptive", S20="descriptive")
MEANS = dict(A=100, S30=62, S=65, SBT=120, A2=98, S50=68, S20=60)


def test_supported_when_cheaper_reaching_and_not_less_accurate():
    res = prereg4.h11_h13(_scores(MEANS), ROLES, "max_gain", n_boot=500)
    assert res["H11"]["overall"] == "supported" and res["H11"]["reach_ok"] and res["H11"]["accuracy"]["non_inferior"]
    assert res["H13"]["overall"] == "supported"                                        # -48% against SBT
    assert res["H12"]["overall"] in ("inconclusive", "refuted")                         # 62 against 65 is not a 10% gain
    assert set(res["shift"]) == set(T) and res["shift"][T[0]] == pytest.approx(2.0, abs=1.0)   # A2 is 2% cheaper than A: shift = the gain of the best further tuning


def test_gain_must_exceed_the_retuning_shift():
    means = dict(MEANS, A2=60)                                                        # a second tuning of A as cheap as S30
    res = prereg4.h11_h13(_scores(means), ROLES, "max_gain", n_boot=500)
    assert res["H11"]["overall"] == "inconclusive"


def test_reach_condition_guards_every_positive_verdict():
    res = prereg4.h11_h13(_scores(MEANS, reach=dict(S30=15)), ROLES, "max_gain", n_boot=500)     # 15 of 20 < 16
    assert res["H11"]["overall"] == "inconclusive" and not res["H11"]["reach_ok"] and res["H13"]["overall"] == "inconclusive"
    res16 = prereg4.h11_h13(_scores(MEANS, reach=dict(S30=16)), ROLES, "max_gain", n_boot=500)
    assert res16["H11"]["overall"] == "supported" and res16["H11"]["reach_ok"]
    # the negative verdict needs no reach condition
    slow = prereg4.h11_h13(_scores(dict(MEANS, S30=130), reach=dict(S30=2)), ROLES, "max_gain", n_boot=500)
    assert slow["H11"]["overall"] == "refuted" and not slow["H11"]["reach_ok"]


def test_accuracy_non_inferiority_is_part_of_h11():
    res = prereg4.h11_h13(_scores(MEANS, acc=dict(S30=0.889)), ROLES, "max_gain", n_boot=500)    # -0.6 points
    assert res["H11"]["overall"] == "inconclusive" and not res["H11"]["accuracy"]["non_inferior"]
    assert res["H11"]["accuracy"]["point"] == pytest.approx(-0.6, abs=0.1)
    assert res["H13"]["overall"] == "supported"                                            # the accuracy condition belongs to H11 only
    ok = prereg4.h11_h13(_scores(MEANS, acc=dict(S30=0.8935)), ROLES, "max_gain", n_boot=500)   # -0.15 points: within the margin
    assert ok["H11"]["overall"] == "supported"


def test_acc_diff_is_paired_and_in_points():
    p, lo, hi = prereg4.acc_diff([0.90] * 10, [0.91] * 10, n_boot=200)
    assert p == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    a = np.array([0.90, 0.92, 0.88, 0.91])
    p, lo, hi = prereg4.acc_diff(a, a + np.array([0.01, 0.01, 0.01, 0.01]), n_boot=500)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)                          # a constant paired difference has no spread


def test_role_and_pairing_checks():
    sc = _scores(MEANS)
    with pytest.raises(ValueError, match="reference"):
        prereg4.h11_h13(sc, {**ROLES, "A": "descriptive", "S50": "reference"}, "max_gain", n_boot=100)
    with pytest.raises(ValueError, match="needs the group"):
        prereg4.h11_h13(sc, {**ROLES, "SBT": "descriptive"}, "max_gain", n_boot=100)
    bad = {g: dict(v) for g, v in sc.items()}
    bad["S"].pop(SEEDS[0])
    with pytest.raises(ValueError, match="paired"):
        prereg4.h11_h13(bad, ROLES, "max_gain", n_boot=100)


def test_descriptive_lists_every_group_and_s20_plateau_replication():
    res = prereg4.h11_h13(_scores(MEANS, reach=dict(S20=1), acc=dict(S20=0.887)), ROLES, "max_gain", n_boot=300)
    assert set(res["descriptive"]) == set(ROLES)
    d = res["descriptive"]["S20"]
    assert d[T[1]]["n_reached"] == 1 and d["acc_vs_A"][0] == pytest.approx(-0.8, abs=0.1) and "vs_S30" in d[T[0]] and "vs_A" in d[T[0]]
    assert "vs_A" not in res["descriptive"]["A"][T[0]] and "vs_S30" not in res["descriptive"]["S30"][T[0]]


# ----------------------------------------------------------------------------- the script and the runner
def _write_run(out, cfg, seed, accs, flops_per_eval=1e9):
    hdr = {"_header": True, "run_id": "x", "config": {**cfg, "seed": seed}, "git_commit": "abc1234", "git_dirty": False}
    rows = [dict(step=50 * (i + 1), flops=flops_per_eval * (i + 1), val_acc=a) for i, a in enumerate(accs)]
    path = pathlib.Path(out) / f"20261129_{cfg['stage']}_{cfg['arm']}_s{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in [hdr] + rows) + "\n")


def test_script_loads_runs_and_reports(tmp_path):
    an = load_script("analyze_prereg4")
    plan = tmp_path / "plan.yaml"
    doc = yaml.safe_load(open(PLAN))
    doc["out_dir"] = str(tmp_path / "out")
    for g in doc["groups"]:
        g["seeds"] = "2700-2709"
        g["config"] = str(REPO / g["config"])
    doc["seed_block"] = "2700-2709"
    plan.write_text(yaml.safe_dump(doc))
    groups = final.load_plan(plan, repo=REPO)
    for g in groups:
        for s in g["seeds"]:
            k = {"A": 40, "A2": 39, "S30": 25, "S": 30, "SBT": 55, "S50": 30, "S20": 24}[g["name"]]
            accs = np.minimum(0.85 + 0.002 * np.arange(1, 61), 0.9)                          # reaches 0.89 at the 21st evaluation
            accs = np.concatenate([accs[:k], np.full(60 - k, 0.9)]) if False else np.interp(np.arange(60), [0, k, 59], [0.5, 0.895, 0.897])
            _write_run(tmp_path / "out", g["cfg"], s, accs, flops_per_eval=1e9 * (1.0 if g["name"] != "SBT" else 2.0))
    scores, roles, meta, prov = an.load_scores(plan, repo=REPO)
    assert set(scores) == set(roles) and len(scores["S30"]) == 10 and prov == {("abc1234", False): 70}
    assert all(0.85 < scores[g][2700]["final"] < 0.9 for g in scores)
    res = prereg4.h11_h13(scores, roles, "max_gain", n_boot=300)
    text = an.report({**res, "pre_registered_rule": True, "provenance": {"abc1234|dirty=False": 70}, "provenance_ok": True})
    assert "VERDICT H11" in text and "VERDICT H12" in text and "VERDICT H13" in text and "non-inferior" in text and "S20" in text
    an.write_csv(res, tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().startswith("group,")
    # a missing seed stops the analysis
    (next((tmp_path / "out").glob("*prereg4-S30_selective_s2700.jsonl"))).unlink()
    with pytest.raises(ValueError, match="missing"):
        an.load_scores(plan, repo=REPO)


def test_runner_dry_run_lists_the_plan(capsys):
    rf = load_script("run_final")
    argv = sys.argv
    sys.argv = ["run_final.py", "--plan", str(PLAN), "--dry-run"]
    try:
        rf.main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert "lock tag prereg-v4" in out and "results/raw/prereg_v4" in out
