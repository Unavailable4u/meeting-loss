# Setting study 2: why does the selective backward pass stop 0.8 points short on Fashion-MNIST?

Status: run 2026-11-29 (E-038, E-039; F-035) | Type: exploratory (D-015) | Decision: D-032 | Drift: DR-025 | Follows: E-037, F-033 (setting study 1, tag f1) | Reuses: the f1 runs of A, A2, S20 and SBT (seeds 2500 to 2509), the targets 0.885 / 0.89

## Why
In f1 the selective backward pass S20 (20% of the rows by loss, no warm-up, arm A's hyperparameters) reached the low target in 10 of 10 seeds but the high target in 1 of 10, and ended 0.8 points below A. Its "-14.3%" at the high target came from charging nine misses the whole (cheap) run, and the rule had no reach condition (E-037, interpretation 1). Two questions follow, and this follow-up tests them on the same seeds:
1. **Can a kept fraction, a warm-up or a tuning on the dataset remove the plateau**, so that the method reaches both targets at a lower cost than A? (Hyperparameters tuned for MNIST were carried over unchanged in S20; D-014 says a new task needs its own tuning.)
2. **Is the lower plateau caused by choosing rows by loss, or just by training on fewer rows per step?** A random 20% of the rows (R20) answers it.

## Groups of f2 (7 groups x 10 seeds = 70 runs, seeds 2500 to 2509, the same as f1, so the comparison with the f1 runs is paired)
References, read from the f1 logs (not rerun): **A**, **A2** (second tuning of A: the re-tuning shift), **S20** (the f1 selective arm), **SBT** (Selective-Backprop tuned).
New groups, all with `arm: selective`: **S30** and **S50** (kept fraction 0.3 / 0.5, no warm-up, A's hyperparameters), **S20w100** and **S30w100** (warm-up of 100 full-backward steps, as in E-010), **R20** (20% of the rows at random, no warm-up: the control), **TS20** and **TS50** (kept fraction 0.2 / 0.5, no warm-up, hyperparameters tuned on Fashion-MNIST: tag t19, sweep arms `f_sel20` and `f_sel50`, 25 trials x 2 selection seeds each, selection target = the high target 0.89).

## Decision rules (fixed before any run; FLOPs to the two targets, rule `two` of D-018, misses charged the whole run, paired change of the mean, 95% bootstrap interval; written into `exploratory/setting.py`)
- **Each variant (and S20, for the record) against A:** the margin rule of D-019 per target (point change <= -15%, interval excludes 0, gain above the re-tuning shift of A by rule `max_gain`; both targets agree), **plus a reach condition: the positive verdict (HOLDS) also needs at least 8 of 10 seeds to reach both targets, otherwise INCONCLUSIVE.** The negative verdict (DOES NOT HOLD) needs no reach condition. This repairs the flaw found in E-037; the f1 outputs themselves are not changed.
- **FIXED BY <variants>** if at least one of the seven new variants HOLDS, else **NOT FIXED**. Seven comparisons are made, so a HOLDS is a candidate for a confirmatory run on fresh seeds, never a claim.
- **Plateau reading (R20 against S20, mean final accuracy over the last 5 evaluations, 95% interval over seeds, independent resampling):** LOSS SELECTION LOWERS THE PLATEAU if R20 is at least 0.3 points higher and the interval lies above 0; FEWER ROWS, NOT SELECTION if the whole interval lies inside +-0.3 points; otherwise UNCLEAR.
- Final accuracy against A (points, interval) is printed for every variant and decides nothing.

## What is built (additions only; DR-025)
`src/sweep.py`: sweep arms `selective50w0` (MNIST arm, kept fraction 0.5), `f_sel20` and `f_sel50` (= `selective20w0` / `selective50w0` with `dataset: fmnist`), listed in `FMNIST_SELECTIVE_ARMS`, kept apart from the t17 list. `exploratory/setting.py`: tag f2, `GROUPS_F2`, the reach condition in `decide_margin` (default off, so f1 outputs are reproduced), `analyze_f2`, `report_f2`. `scripts/run_setting.py`: tag f2 reads the references from `results/raw/setting/f1/` and writes `results/processed/setting_f2.csv`. `tests/test_setting.py` (23 tests; full suite 416 passed: plan and derived configs, sweep arms, the reach condition, the three plateau readings, a tiny end-to-end run).

## Known risks
1. 7 comparisons on 10 seeds: a lucky HOLDS is likely enough that it must be rerun. 2. TS20 and TS50 are tuned on 2 selection seeds, like every other arm; the tuning noise on Fashion-MNIST was about 2% between two tunings (A2 against A). 3. The reference S20 is the f1 run, tuned only through A; R20 uses the same hyperparameters, so the plateau reading is about row choice, not tuning. 4. "FEWER ROWS" is a reading about the final accuracy within this training budget (3,000 steps), not about convergence in general.

## Commands, in order (repository root; one at a time, each after the previous one has finished)
```
git am f1-results-writeup.patch                # if not applied yet
git am setting-fmnist-selective.patch
python -m pytest -q                            # 416 passed
nohup python scripts/run_sweep.py --tag t19 --arms f_sel20 f_sel50 --seeds 19000 19001 --workers 4 --threads 1 > t19.log 2>&1 &
```
When `t19.log` shows 100/100:
```
python scripts/analyze.py select --tag t19 --write-configs     # no "incomplete trials" line may appear; paste the output
git add -A && git commit -m "tuned configs t19 (DR-025)"
python scripts/run_setting.py --tag f2 --write-configs
git add -A && git commit -m "f2 configs (DR-025)"
python scripts/run_setting.py --tag f2 --dry-run               # 70 runs, 0 done
nohup python scripts/run_setting.py --tag f2 --workers 4 --threads 1 > f2.log 2>&1 &
python scripts/run_setting.py --tag f2 --analyze-only          # when f2.log is finished
git add -A && git commit -m "f2 results" && git push -u origin HEAD:main
```
Estimated time at the f1 speed: t19 about 1.5 hours, f2 about 1 hour.

## After the runs
Done: E-038 (t19), E-039 (f2), F-035. Pre-written outputs: FIXED BY S30, S50, S30w100, TS50; plateau reading UNCLEAR (R20 minus S20 = -1.01 points; the rule had no branch for R20 lower, noted in E-039 and F-035).
To do: a variant that HOLDS goes to a confirmatory run on fresh seeds before any claim in `paper/CLAIMS.md`; then the deep plain MLP with SGD (check C).
