"""Machinery for prereg-v5 (decision D-038): the plan, the analysis of H14 and H15 (margin 5%, reach condition, accuracy non-inferiority, no shift),
the loader, the report and the runner's dry run. Written before the lock; no torch needed."""
import json
import pathlib
import sys

import numpy as np
import pytest
import yaml

from src import final, prereg5

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scripts_loader import load_script  # noqa: E402

PLAN = REPO / "configs" / "prereg_v5_plan.yaml"
SEEDS = {"G": list(range(3300, 3320)), "C": list(range(3400, 3420))}


# ----------------------------------------------------------------------------- constants and the committed plan
def test_constants_are_as_decided_and_targets_match_the_probes():
    assert prereg5.ALPHA == pytest.approx(0.05 / 2) and prereg5.N_HYPOTHESES == 2 and prereg5.MARGIN == 5.0
    assert prereg5.REACH_MIN == 0.8 and prereg5.ACC_TOL_PTS == 0.3
    assert prereg5.SETTINGS["G"]["targets"] == (0.53, 0.535) and prereg5.SETTINGS["C"]["targets"] == (0.63, 0.635)
    prereg5.check_targets(REPO)
    for key, name in (("G", "cifar10"), ("C", "cifar10cnn")):
        assert json.load(open(REPO / "configs" / "datasets" / f"{name}_targets.json"))["targets"] == list(prereg5.SETTINGS[key]["targets"])


def test_check_targets_refuses_other_targets(tmp_path):
    (tmp_path / "configs" / "datasets").mkdir(parents=True)
    for name, t in (("cifar10", [0.53, 0.535]), ("cifar10cnn", [0.62, 0.635])):
        (tmp_path / "configs" / "datasets" / f"{name}_targets.json").write_text(json.dumps({"targets": t}))
    with pytest.raises(ValueError, match="written for"):
        prereg5.check_targets(tmp_path)


def test_setting_of():
    assert prereg5.setting_of("G_B") == "G" and prereg5.setting_of("C_A2") == "C"
    with pytest.raises(ValueError):
        prereg5.setting_of("X_B")


def test_committed_plan_matches_d038():
    groups = final.load_plan(PLAN)
    meta = final.plan_meta(PLAN)
    assert meta["lock_tag"] == "prereg-v5" and meta["out_dir"] == "results/raw/prereg_v5" and meta["seed_block"] == [3300, 3419]
    assert meta["shift_rule"] is None and meta["horizon_steps"] == 3000
    by = {g["name"]: g for g in groups}
    assert {n: g["role"] for n, g in by.items()} == prereg5.expected_roles()
    assert sum(len(g["seeds"]) for g in groups) == 120
    for n, g in by.items():
        assert g["seeds"] == SEEDS[prereg5.setting_of(n)] and g["horizon"] == 3000
        assert g["config"] == prereg5.GROUP_CONFIGS[n]
        assert g["cfg"]["dataset"] == prereg5.SETTINGS[prereg5.setting_of(n)]["dataset"]
    assert len({(g["cfg"]["stage"], g["cfg"]["arm"]) for g in groups}) == 6                    # no two groups share a log name
    arms = {n: by[n]["cfg"]["arm"] for n in by}
    assert arms == dict(G_A2="base", G_A="base", G_B="deepsup", C_A2="base", C_A="base", C_B="deepsup")
    # the reference is the second tuning (t23, t25), the primary the first tuning of B (t22, t24)
    assert "t23" in by["G_A2"]["cfg"]["stage"] and "t25" in by["C_A2"]["cfg"]["stage"]
    assert "t22" in by["G_B"]["cfg"]["stage"] and "t24" in by["C_B"]["cfg"]["stage"]
    assert "configs/tuned" not in meta["locked_paths"] and "src" in meta["locked_paths"]
    for g in groups:
        assert g["config"] in meta["locked_paths"]
    for p in meta["locked_paths"]:
        assert (REPO / p).exists() or p in ("docs/HYPOTHESES.md", "docs/METHOD.md"), p


def test_seeds_are_fresh():
    from exploratory import deep, meetnet, oracle, setting
    used = set(meetnet.TAGS["mn1"]["seeds"]) | set(range(1300, 1320)) | set(range(2300, 2320)) | set(range(2700, 2720)) | set(range(0, 100))
    for tag in ("f1", "f2", "g1", "g2", "h1"):
        used |= set(setting.TAGS[tag]["seeds"])
    used |= set(deep.TAGS["c1"]["seeds"]) | set(deep.PROBE["seeds"]) | {3000, 3001, 3002, 3100, 3101}
    for t in oracle.TAGS.values():
        for seeds in t["seeds"].values():
            used |= set(seeds)
    mine = set(SEEDS["G"]) | set(SEEDS["C"])
    assert not used & mine


# ----------------------------------------------------------------------------- the analysis
def _scores(key, means, spread=0.01, n=20, reach=None, acc=None, seed=0):
    t = prereg5.SETTINGS[key]["targets"]
    rng = np.random.default_rng(seed)
    reach, acc = reach or {}, acc or {}
    common = rng.normal(1.0, 0.05, n)                                    # a shared seed effect, so the paired bootstrap has something to pair
    out = {}
    for g, m in means.items():
        out[g] = {}
        k = reach.get(g, n)
        noise = rng.normal(1.0, spread, n)
        for i, s in enumerate(SEEDS[key][:n]):
            f = m * common[i] * noise[i]
            out[g][s] = {x: dict(score=f, reached=i < k, steps=1000, flops=f) for x in t}
            out[g][s]["final"] = acc.get(g, 0.55) + 0.0005 * rng.normal()
    return out


def _means(ref, prim, key="G"):
    s = prereg5.SETTINGS[key]
    return {s["reference"]: ref, s["primary"]: prim, s["descriptive"][0]: ref * 1.12}


def test_supported_when_cheaper_reaching_and_not_less_accurate():
    r = prereg5.analyze_setting(_scores("G", _means(100, 88)), "G", n_boot=500)
    assert r["overall"] == "supported" and r["hypothesis"] == "H14" and r["reach_ok"] and r["accuracy"]["non_inferior"]
    assert all(x["verdict"] == "supported" for x in r["per_target"].values())
    r = prereg5.analyze_setting(_scores("C", _means(100, 90, "C")), "C", n_boot=500)
    assert r["overall"] == "supported" and r["hypothesis"] == "H15"


def test_gain_below_the_margin_is_not_supported():
    r = prereg5.analyze_setting(_scores("G", _means(100, 97), spread=0.08), "G", n_boot=500)   # -3%, noisy: below the margin, not excluded
    assert r["overall"] == "inconclusive" and all(x["verdict"] == "inconclusive" for x in r["per_target"].values())
    assert prereg5.analyze_setting(_scores("G", _means(100, 97)), "G", n_boot=500)["overall"] == "refuted"   # -3%, precise: gains of 5% excluded
    assert prereg5.analyze_setting(_scores("G", _means(100, 100)), "G", n_boot=500)["overall"] in ("refuted", "inconclusive")


def test_refuted_when_the_interval_excludes_a_gain_of_the_margin():
    r = prereg5.analyze_setting(_scores("G", _means(100, 104), spread=0.005), "G", n_boot=500)
    assert r["overall"] == "refuted"


def test_no_retuning_shift_is_applied():
    # A (descriptive) is 12% worse than A2 here; a shift rule on it would block a 9% gain, the plan has none
    r = prereg5.analyze_setting(_scores("G", _means(100, 91)), "G", n_boot=500)
    assert r["overall"] == "supported" and all(x["verdict"] == "supported" for x in r["per_target"].values())


def test_reach_condition_guards_the_positive_verdict():
    r = prereg5.analyze_setting(_scores("G", _means(100, 80), reach={"G_B": 15}), "G", n_boot=500)   # 15 of 20 < 80%
    assert not r["reach_ok"] and r["overall"] == "inconclusive"
    assert prereg5.analyze_setting(_scores("G", _means(100, 80), reach={"G_B": 16}), "G", n_boot=500)["overall"] == "supported"


def test_accuracy_non_inferiority_is_part_of_the_hypothesis():
    r = prereg5.analyze_setting(_scores("G", _means(100, 80), acc={"G_B": 0.55 - 0.01}), "G", n_boot=500)   # one point worse
    assert not r["accuracy"]["non_inferior"] and r["overall"] == "inconclusive"
    assert r["accuracy"]["point"] == pytest.approx(-1.0, abs=0.1)


def test_acc_diff_is_paired_and_in_points():
    p, lo, hi = prereg5.acc_diff([0.5, 0.6, 0.7], [0.51, 0.61, 0.71], n_boot=200)
    assert p == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_pairing_and_group_checks():
    s = _scores("G", _means(100, 80))
    bad = {**s, "G_B": {k: v for k, v in s["G_B"].items() if k != 3300}}
    with pytest.raises(ValueError, match="same seeds"):
        prereg5.analyze_setting(bad, "G")
    with pytest.raises(ValueError, match="missing"):
        prereg5.analyze_setting({"G_B": s["G_B"]}, "G")


def test_settings_are_analysed_separately():
    both = {**_scores("G", _means(100, 80)), **_scores("C", _means(100, 99, "C"))}
    res = prereg5.analyze_all(both, n_boot=300)
    assert set(res) == {"G", "C"} and res["G"]["overall"] == "supported" and res["C"]["overall"] != "supported"
    assert set(prereg5.analyze_all(_scores("G", _means(100, 80)), n_boot=300)) == {"G"}


def test_descriptive_lists_the_first_tuning_and_the_noise_floor():
    r = prereg5.analyze_setting(_scores("G", _means(100, 88)), "G", n_boot=300)
    assert set(r["descriptive"]) == {"G_A2", "G_B", "G_A"}
    t = prereg5.SETTINGS["G"]["targets"][0]
    assert r["descriptive"]["G_A"][t]["vs_ref"][0] == pytest.approx(12.0, abs=2.0)
    assert r["noise_floor"][t] == pytest.approx(1.12, abs=0.03)


# ----------------------------------------------------------------------------- the script and the runner
def _write_run(out, cfg, seed, accs, flops_per_eval=1e9):
    hdr = {"_header": True, "run_id": "x", "config": {**cfg, "seed": seed}, "git_commit": "abc1234", "git_dirty": False}
    rows = [dict(step=50 * (i + 1), flops=flops_per_eval * (i + 1), val_acc=a) for i, a in enumerate(accs)]
    path = pathlib.Path(out) / f"20261204_{cfg['stage']}_{cfg['arm']}_s{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in [hdr] + rows) + "\n")


def _tmp_plan(tmp_path):
    doc = yaml.safe_load(open(PLAN))
    doc["out_dir"] = str(tmp_path / "out")
    for g in doc["groups"]:
        g["seeds"] = "3300-3309" if g["name"].startswith("G") else "3400-3409"
        g["config"] = str(REPO / g["config"])
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    return plan


def test_script_loads_runs_and_reports(tmp_path):
    an = load_script("analyze_prereg5")
    plan = _tmp_plan(tmp_path)
    groups = final.load_plan(plan, repo=REPO)
    k = {"G_A2": 40, "G_B": 34, "G_A": 44, "C_A2": 40, "C_B": 35, "C_A": 46}
    for g in groups:
        top = 0.56 if g["name"].startswith("G") else 0.66
        for s in g["seeds"]:
            accs = np.interp(np.arange(60), [0, k[g["name"]], 59], [0.2, top, top + 0.002])
            _write_run(tmp_path / "out", g["cfg"], s, accs)
    scores, meta, prov = an.load_scores(plan, repo=REPO)
    assert len(scores) == 6 and len(scores["G_B"]) == 10 and prov == {("abc1234", False): 60}
    out = an.analyze(plan, repo=REPO, n_boot=300)
    assert out["complete"] and out["provenance_ok"] and set(out["settings"]) == {"G", "C"}
    text = an.report(out)
    assert "VERDICT H14" in text and "VERDICT H15" in text and "non-inferior" in text and "G_A" in text and "C_A" in text
    an.write_csv(out, tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().startswith("setting,")
    # one setting alone is reported but marked as partial, and writes no csv
    part = an.analyze(plan, repo=REPO, n_boot=300, settings=("G",))
    assert not part["complete"] and "only part of the plan" in an.report(part)
    # a missing seed stops the analysis
    next((tmp_path / "out").glob("*final-t22-g_deepsup-two_deepsup_s3300.jsonl")).unlink()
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
    assert "lock tag prereg-v5" in out and "results/raw/prereg_v5" in out and "6 groups, 120 runs" in out
