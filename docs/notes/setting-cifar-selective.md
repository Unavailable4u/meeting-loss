# Setting study 3b: the winning selective variants on CIFAR-10 (tag g2)

Status: built 2026-12-01 | Type: exploratory (D-015) | Decision: D-036 | Drift: DR-032 | Follows: setting study 3 (g1, F-038)

## Why
On CIFAR-10 with flattened pixels the selective backward pass at kept fractions 0.3 and 0.5 (and tuned at 0.3) did not reach the targets and was behind A at every FLOP budget (E-044). The MNIST winner (S20w0), the warm-up variant and the random-row control were not run there. g2 runs them, plus a larger fraction.

## Groups (4 groups x 10 seeds = 40 runs, seeds 2900 to 2909 as in g1; A's tuned hyperparameters, no new tuning)
S20w0 (kept 0.2, no warm-up), S30w100 (kept 0.3, warm-up of 100 full-backward steps), R30 (30% of the rows at random, no warm-up: the control), S70 (kept 0.7, no warm-up). References, read from the g1 runs (paired): A, A2, S30, S50.

## Rules (fixed before any run; the same as the docstring of `exploratory/setting.py`)
Each variant against A: the margin rule of D-019 (15%, the shift of A from A2, `max_gain`) with the reach condition (HOLDS needs at least 8 of 10 seeds at both targets); FAILS TO REACH below 5 of 10 at the low target; VOID if A itself fails. Reading 1: ANY SELECTIVE VARIANT HOLDS (S20w0, S30w100 or S70; R30 is a control) or NO SELECTIVE VARIANT HOLDS (R30 alone HOLDING is reported as RANDOM ROWS HOLD). Reading 2, selection or rows: R30 against S30 (same fraction and cost per step), mean final accuracy: LOSS SELECTION LOWERS ACCURACY (R30 at least 0.3 points higher, interval above 0), LOSS SELECTION HELPS (at least 0.3 lower, interval below 0), FEWER ROWS, NOT SELECTION (interval inside +-0.3), else UNCLEAR. Reading 3, trend: mean final accuracy by kept fraction 0.2, 0.3, 0.5, 0.7, 1.0 (A), MONOTONE IN THE FRACTION or NOT MONOTONE (descriptive). Accuracy against A is reported, never deciding. Four comparisons: a HOLDS is a candidate for a confirmatory run, never a claim.

## Commands (repository root, the virtual environment active; the g1 results must be in `results/raw/setting/g1/`)
```
git am <g1 write-up patch>            # if not applied yet
git am setting-cifar-selective.patch
python -m pytest -q                                          # 532 passed
python scripts/run_setting.py --tag g2 --write-configs
git add -A && git commit -m "g2 configs (DR-032)"
python scripts/run_setting.py --tag g2 --dry-run             # 40 runs, 0 done
nohup python scripts/run_setting.py --tag g2 --workers 4 --threads 1 > g2.log 2>&1 &
python scripts/run_setting.py --tag g2 --analyze-only        # when g2.log is finished
git add -A && git commit -m "g2 results" && git push
```
Time: 40 of g1's 110 runs, so roughly a third of g1's run time (the selective groups are cheaper per run than A).
