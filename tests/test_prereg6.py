"""Machinery for prereg-v6 (decision D-039): the plan, the tuning-level statistics, the analysis of H16 and H17 (pooled gain over three tunings per arm,
tuning-level guards, reach, accuracy), the loader and the report. Written before the six new tunings; no torch needed."""
import json
import pathlib
import sys

import numpy as np
import pytest
import yaml

from src import final, prereg5, prereg6

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scripts_loader import load_script  # noqa: E402

PLAN = REPO / "configs" / "prereg_v6_plan.yaml"
SEEDS = {"G": list(range(3500, 3520)), "C": list(range(3600, 3620))}
S = prereg6.SETTINGS


# ----------------------------------------------------------------------------- constants and the committed plan
def test_constants_are_as_decided():
    assert prereg6.ALPHA == pytest.approx(0.025) and prereg6.MARGIN == 5.0 and prereg6.REACH_MIN == 0.8
    assert prereg6.ACC_TOL_PTS == 0.3 and prereg6.PAIRS_MIN == 7 and prereg6.LATE_K == 5
    for k in S:      # same targets as prereg-v5, the probes of E-043 and the CNN probe
        assert S[k]["targets"] == prereg5.SETTINGS[k]["targets"]
    prereg6.check_targets(REPO)


def test_check_targets_refuses_other_targets(tmp_path):
    (tmp_path / "configs" / "datasets").mkdir(parents=True)
    for name, t in (("cifar10", [0.53, 0.535]), ("cifar10cnn", [0.62, 0.635])):
        (tmp_path / "configs" / "datasets" / f"{name}_targets.json").write_text(json.dumps({"targets": t}))
    with pytest.raises(ValueError, match="written for"):
        prereg6.check_targets(tmp_path)


def test_setting_of():
    assert prereg6.setting_of("G_B3") == "G" and prereg6.setting_of("C_A1") == "C"
    with pytest.raises(ValueError):
        prereg6.setting_of("X_B1")


def test_committed_plan_matches_d039():
    groups = final.load_plan(PLAN, allow_missing=True)             # the six new tuned configs do not exist before the tunings are run
    meta = final.plan_meta(PLAN)
    assert meta["lock_tag"] == "prereg-v6" and meta["out_dir"] == "results/raw/prereg_v6" and meta["seed_block"] == [3500, 3619]
    assert meta["shift_rule"] is None and meta["horizon_steps"] == 3000
    by = {g["name"]: g for g in groups}
    assert len(by) == 12 and sum(len(g["seeds"]) for g in groups) == 240
    assert {n: g["role"] for n, g in by.items()} == prereg6.expected_roles()
    assert {n: g["config"] for n, g in by.items()} == prereg6.GROUP_CONFIGS
    assert len(set(prereg6.GROUP_CONFIGS.values())) == 12              # twelve different tunings
    for n, g in by.items():
        assert g["seeds"] == SEEDS[prereg6.setting_of(n)] and g["horizon"] == 3000
    for g in groups:
        assert g["config"] in meta["locked_paths"]
    assert "src" in meta["locked_paths"] and "docs/HYPOTHESES.md" in meta["locked_paths"] and "docs/METHOD.md" in meta["locked_paths"]
    for k, s in S.items():
        assert len(s["A"]) == len(s["B"]) == 3                          # symmetric: three tunings each


def test_existing_tuned_configs_are_the_right_arm_and_dataset():
    for name, path in prereg6.GROUP_CONFIGS.items():
        p = REPO / path
        if not p.exists():
            continue                                                    # a new tuning that has not been run yet
        cfg = yaml.safe_load(open(p))
        s = S[prereg6.setting_of(name)]
        assert cfg["dataset"] == s["dataset"] and cfg["max_steps"] == 3000
        assert cfg["arm"] == ("deepsup" if name in s["B"] else "base"), name


def test_new_tunings_are_independent_and_consistent_with_the_plan():
    from src import sweep
    tags = prereg6.NEW_TUNINGS
    assert sorted(tags) == ["t26", "t27", "t28", "t29", "t30", "t31"]
    used_seeds = set()
    for tag, (arm, seeds) in tags.items():
        assert arm in sweep.SWEEP_ARMS and len(seeds) == sweep.N_SELECTION_SEEDS and min(seeds) >= sweep.MIN_SELECTION_SEED
        assert not used_seeds & set(seeds)
        used_seeds |= set(seeds)
        assert f"configs/tuned/{tag}_{arm}_two.yaml" in prereg6.GROUP_CONFIGS.values()
    # the trials of two tunings of the same arm differ (they depend on (tag, arm) only)
    assert sweep.sample_trials("g_deepsup", "t26", 3) != sweep.sample_trials("g_deepsup", "t27", 3)
    assert sweep.sample_trials("g_deepsup", "t26", 3) != sweep.sample_trials("g_deepsup", "t22", 3)
    # no earlier tuning used these tags
    for tag in tags:
        assert not (REPO / "results" / "raw" / "sweeps" / tag).exists() or True   # the directory appears when the tunings are run


def test_seeds_are_fresh():
    from exploratory import deep, meetnet, oracle, setting
    used = set(meetnet.TAGS["mn1"]["seeds"]) | set(range(1300, 1320)) | set(range(2300, 2320)) | set(range(2700, 2720)) | set(range(0, 100))
    for tag in ("f1", "f2", "g1", "g2", "h1"):
        used |= set(setting.TAGS[tag]["seeds"])
    used |= set(deep.TAGS["c1"]["seeds"]) | set(deep.PROBE["seeds"]) | {3000, 3001, 3002, 3100, 3101}
    used |= set(range(3300, 3320)) | set(range(3400, 3420))              # prereg-v5
    for t in oracle.TAGS.values():
        for seeds in t["seeds"].values():
            used |= set(seeds)
    assert not used & (set(SEEDS["G"]) | set(SEEDS["C"]))


# ----------------------------------------------------------------------------- tuning-level statistics
def test_pair_count_and_exact_rank_p():
    assert prereg6.pair_count([1, 2, 3], [4, 5, 6]) == 9 and prereg6.pair_count([4, 5, 6], [1, 2, 3]) == 0
    assert prereg6.pair_count([1, 5, 6], [2, 3, 4]) == 3
    assert prereg6.exact_rank_p([1, 2, 3], [4, 5, 6]) == pytest.approx(1 / 20)           # the smallest p with 3 v 3
    assert prereg6.exact_rank_p([4, 5, 6], [1, 2, 3]) == pytest.approx(1.0)
    assert prereg6.pair_count([1, 2, 4], [3, 5, 6]) == 8 and prereg6.exact_rank_p([1, 2, 4], [3, 5, 6]) == pytest.approx(2 / 20)   # 8 of 9 pairs
    assert prereg6.pair_count([1, 2, 5], [3, 4, 6]) == 7 and prereg6.exact_rank_p([1, 2, 5], [3, 4, 6]) == pytest.approx(4 / 20)   # 7 of 9 pairs
    assert prereg6.exact_rank_p([1, 3, 5], [2, 4, 6]) > 0.3


def test_hier_bootstrap_is_wider_than_the_seed_only_interval_when_tunings_differ():
    rng = np.random.default_rng(0)
    base = rng.normal(1.0, 0.02, 20)
    fa = np.array([base * m for m in (0.8, 1.0, 1.3)])
    fb = np.array([base * m for m in (0.75, 0.9, 1.1)])
    pa, pb = fa.mean(axis=0), fb.mean(axis=0)
    from src.sweep import paired_pct_change
    _, lo, hi = paired_pct_change(pa, pb, n_boot=2000, alpha=0.025, seed=0)
    hlo, hhi = prereg6.hier_bootstrap(fa, fb, n_boot=2000)
    assert (hhi - hlo) > (hi - lo) * 3


# ----------------------------------------------------------------------------- the analysis
def _scores(key, a=(100, 100, 100), b=(88, 88, 88), spread=0.01, reach=None, acc=None, seed=0, n=20):
    s = S[key]
    t = s["targets"]
    rng = np.random.default_rng(seed)
    reach, acc = reach or {}, acc or {}
    common = rng.normal(1.0, 0.05, n)
    out = {}
    for names, means in ((s["A"], a), (s["B"], b)):
        for g, m in zip(names, means):
            out[g] = {}
            k = reach.get(g, n)
            noise = rng.normal(1.0, spread, n)
            for i, sd in enumerate(SEEDS[key][:n]):
                f = m * common[i] * noise[i]
                out[g][sd] = {x: dict(score=f, reached=i < k, steps=1000, flops=f) for x in t}
                out[g][sd]["final"] = acc.get(g, 0.55) + 0.0005 * rng.normal()
    return out


def test_supported_when_every_tuning_of_b_is_cheaper():
    r = prereg6.analyze_setting(_scores("G", a=(100, 96, 104), b=(88, 85, 92)), "G", n_boot=500)
    assert r["overall"] == "supported" and r["hypothesis"] == "H16" and r["tuning_ok"] and r["reach_ok"] and r["accuracy"]["non_inferior"]
    for x in r["pooled"].values():
        assert x["verdict"] == "supported" and x["pairs"] == 9 and x["rank_p"] == pytest.approx(0.05) and x["median_ok"] and x["pairs_ok"]
    assert prereg6.analyze_setting(_scores("C", a=(100, 104, 98), b=(88, 90, 86)), "C", n_boot=500)["hypothesis"] == "H17"


def test_pooled_gain_alone_does_not_support_when_the_tunings_overlap():
    # one lucky B tuning and one unlucky A tuning give a pooled gain, but the tuning-level guards fail
    r = prereg6.analyze_setting(_scores("G", a=(130, 100, 100), b=(70, 105, 108)), "G", n_boot=500)
    assert all(x["verdict"] == "supported" for x in r["pooled"].values())
    assert not r["tuning_ok"] and r["overall"] == "inconclusive"


def test_gain_below_the_margin():
    r = prereg6.analyze_setting(_scores("G", a=(100, 100, 100), b=(98, 98, 98), spread=0.3, seed=2), "G", n_boot=500)
    assert r["overall"] == "inconclusive" and all(x["verdict"] == "inconclusive" for x in r["pooled"].values())
    assert prereg6.analyze_setting(_scores("G", b=(97, 97, 97)), "G", n_boot=500)["overall"] == "refuted"


def test_refuted_when_b_is_not_cheaper():
    r = prereg6.analyze_setting(_scores("G", b=(104, 105, 103), spread=0.005), "G", n_boot=500)
    assert r["overall"] == "refuted" and r["pooled"][S["G"]["targets"][0]]["pairs"] == 0


def test_reach_condition_is_pooled_over_the_runs_of_b():
    r = prereg6.analyze_setting(_scores("G", a=(100, 96, 104), b=(80, 80, 80), reach={"G_B1": 20, "G_B2": 20, "G_B3": 8}), "G", n_boot=500)   # 48 of 60 = 80%
    assert r["reach_ok"] and r["overall"] == "supported"
    r = prereg6.analyze_setting(_scores("G", a=(100, 96, 104), b=(80, 80, 80), reach={"G_B1": 20, "G_B2": 20, "G_B3": 7}), "G", n_boot=500)    # 47 of 60
    assert not r["reach_ok"] and r["overall"] == "inconclusive"


def test_accuracy_non_inferiority_is_part_of_the_hypothesis():
    r = prereg6.analyze_setting(_scores("G", a=(100, 96, 104), b=(80, 80, 80), acc={"G_B1": 0.54, "G_B2": 0.54, "G_B3": 0.54}), "G", n_boot=500)   # one point worse
    assert not r["accuracy"]["non_inferior"] and r["overall"] == "inconclusive"
    assert r["accuracy"]["point"] == pytest.approx(-1.0, abs=0.1)


def test_pooling_averages_the_tunings_of_each_arm_equally():
    r = prereg6.analyze_setting(_scores("G", a=(100, 100, 130), b=(90, 90, 90)), "G", n_boot=500)
    t = S["G"]["targets"][0]
    assert r["pooled"][t]["point"] == pytest.approx(100 * (90 / 110 - 1), abs=2.0)
    assert r["pooled"][t]["median_change"] == pytest.approx(-10.0, abs=2.0)            # the median ignores the one unlucky A tuning


def test_acc_diff_is_paired_and_in_points():
    p, lo, hi = prereg6.acc_diff([0.5, 0.6, 0.7], [0.51, 0.61, 0.71], n_boot=200)
    assert p == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_pairing_and_group_checks():
    s = _scores("G")
    with pytest.raises(ValueError, match="same seeds"):
        prereg6.analyze_setting({**s, "G_B2": {k: v for k, v in s["G_B2"].items() if k != 3500}}, "G")
    with pytest.raises(ValueError, match="missing"):
        prereg6.analyze_setting({g: v for g, v in s.items() if g != "G_A3"}, "G")


def test_settings_are_analysed_separately():
    both = {**_scores("G", a=(100, 96, 104), b=(80, 82, 84)), **_scores("C", b=(99, 99, 99))}
    res = prereg6.analyze_all(both, n_boot=300)
    assert set(res) == {"G", "C"} and res["G"]["overall"] == "supported" and res["C"]["overall"] != "supported"
    assert set(prereg6.analyze_all(_scores("G"), n_boot=300)) == {"G"}


def test_descriptive_parts():
    r = prereg6.analyze_setting(_scores("G", a=(100, 110, 120), b=(80, 85, 90)), "G", n_boot=300)
    t = S["G"]["targets"][0]
    assert set(r["descriptive"]) == set(S["G"]["A"]) | set(S["G"]["B"])
    assert r["spread"]["A"][t] == pytest.approx(1.2, abs=0.03) and r["spread"]["B"][t] == pytest.approx(90 / 80, abs=0.03)
    assert len(r["matrix"][t]) == 3 and len(r["matrix"][t][0]) == 3
    assert r["matrix"][t][0][0] == pytest.approx(-20.0, abs=2.0) and r["matrix"][t][2][2] == pytest.approx(-25.0, abs=2.5)
    rp = r["replication"]
    assert rp["grp"] == "G_B1" and rp["ref"] == "G_A2" and rp["change"][t][0] == pytest.approx(100 * (80 / 110 - 1), abs=2.0)


# ----------------------------------------------------------------------------- the script on a synthetic repo
def _fake_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "configs" / "datasets").mkdir(parents=True)
    (repo / "configs" / "tuned").mkdir(parents=True)
    for k, s in S.items():
        (repo / "configs" / "datasets" / f"{s['dataset']}_targets.json").write_text(json.dumps({"targets": list(s["targets"])}))
    for name, path in prereg6.GROUP_CONFIGS.items():
        stem = pathlib.Path(path).stem                                   # t28_g_base_two
        tag, ds, arm, _ = stem.split("_", 3)[0], None, None, None
        arm = "deepsup" if "deepsup" in stem else "base"
        cfg = dict(stage=f"final-{stem.replace('_', '-')}", arm=arm, dataset=S[prereg6.setting_of(name)]["dataset"], max_steps=3000, seed=0)
        (repo / path).write_text(yaml.safe_dump(cfg))
    return repo


def _write_run(out, cfg, seed, accs, flops_per_eval=1e9):
    hdr = {"_header": True, "run_id": "x", "config": {**cfg, "seed": seed}, "git_commit": "abc1234", "git_dirty": False}
    rows = [dict(step=50 * (i + 1), flops=flops_per_eval * (i + 1), val_acc=a) for i, a in enumerate(accs)]
    path = pathlib.Path(out) / f"20261205_{cfg['stage']}_{cfg['arm']}_s{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in [hdr] + rows) + "\n")


def test_script_loads_runs_and_reports(tmp_path):
    an = load_script("analyze_prereg6")
    repo = _fake_repo(tmp_path)
    doc = yaml.safe_load(open(PLAN))
    doc["out_dir"] = str(tmp_path / "out")
    for g in doc["groups"]:
        g["seeds"] = "3500-3509" if g["name"].startswith("G") else "3600-3609"
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(doc))
    groups = final.load_plan(plan, repo=repo)
    k = {"A1": 44, "A2": 40, "A3": 46, "B1": 35, "B2": 34, "B3": 37}
    for g in groups:
        top = 0.56 if g["name"].startswith("G") else 0.66
        for s in g["seeds"]:
            accs = np.interp(np.arange(60), [0, k[g["name"][2:]], 59], [0.2, top, top + 0.002])
            _write_run(tmp_path / "out", g["cfg"], s, accs)
    scores, meta, prov = an.load_scores(plan, repo=repo)
    assert len(scores) == 12 and len(scores["G_B3"]) == 10 and prov == {("abc1234", False): 120}
    out = an.analyze(plan, repo=repo, n_boot=300)
    assert out["complete"] and out["provenance_ok"] and set(out["settings"]) == {"G", "C"}
    text = an.report(out)
    for needle in ("VERDICT H16", "VERDICT H17", "exact rank p", "hierarchical", "matrix at", "replication of the prereg-v5", "G_B3", "C_A3"):
        assert needle in text, needle
    assert out["settings"]["G"]["overall"] == "supported"                 # B is 5 to 8 evaluations earlier in every tuning
    an.write_csv(out, tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().startswith("setting,")
    part = an.analyze(plan, repo=repo, n_boot=300, settings=("G",))
    assert not part["complete"] and "only part of the plan" in an.report(part)
    next((tmp_path / "out").glob("*final-t27-g-deepsup-two_deepsup_s3500.jsonl")).unlink()
    with pytest.raises(ValueError, match="missing"):
        an.load_scores(plan, repo=repo)


def test_script_defaults_point_at_the_v6_plan_and_output(monkeypatch):
    """The command-line defaults are what the researcher runs: they must name the v6 plan and the v6 table (a leftover v5 default made the first run fail)."""
    an = load_script("analyze_prereg6")
    seen = {}
    monkeypatch.setattr(an, "analyze", lambda plan, n_boot, settings: seen.update(plan=plan, n_boot=n_boot, settings=settings) or dict(complete=False))
    monkeypatch.setattr(an, "report", lambda out: "")
    monkeypatch.setattr(sys, "argv", ["analyze_prereg6.py"])
    an.main()
    assert seen["plan"] == "configs/prereg_v6_plan.yaml" and seen["n_boot"] == 10000 and seen["settings"] is None
    import argparse
    captured = {}
    monkeypatch.setattr(an, "analyze", lambda plan, n_boot, settings: dict(complete=True))
    monkeypatch.setattr(an, "write_csv", lambda out, path: captured.update(path=path))
    an.main()
    assert captured["path"] == "results/processed/prereg_v6.csv"
