# Setting study 3: the three method families on CIFAR-10 with flattened pixels (same MLP)

Status: built 2026-11-30 | Type: exploratory (D-015) | Decision: D-035 | Drift: DR-031 | Follows: setting studies 1 and 2 (Fashion-MNIST, F-033 to F-036) and check C (F-037)

## Why
The setting studies move the three method families (selective backward pass, meeting loss and deep supervision, meeting network) to new data. On Fashion-MNIST the selective backward pass saved FLOPs, and confirmed (F-036); the others did not. CIFAR-10 with flattened pixels is a harder problem for the same MLP (the validation accuracy plateaus around 0.5 and the training loss falls far below the validation loss), so it tests whether the selective backward pass still saves FLOPs when the model overfits. The CNN version is the next patch.

## What is built (DR-031)
- `src/datasets.py`: `cifar10` (3,072 inputs, mean (0.4914, 0.4822, 0.4465), std (0.2470, 0.2435, 0.2616)); `input_dim(cfg)`. `src/data.py`: the validation set is the last 5,000 of a fixed random split (45,000 / 5,000). Every network takes its input size from the dataset (784 without `dataset`).
- `src/sweep.py`: arms `g_base`, `g_sb`, `g_meet`, `g_deepsup`, `g_shallow`, `g_mn_match`, `g_mn_fwd`, `g_sel30` (selective backward pass at kept fraction 0.3, no warm-up, own tuning), all with `dataset: cifar10`; same search spaces, 25 trials, 2 selection seeds, 3,000 steps.
- `exploratory/setting.py`, `scripts/run_setting.py`: tag `g1` (seeds 2900 to 2909, paired), 11 groups, derived configs in `configs/setting/g1_*.yaml`. `tests/test_cifar.py` (24 tests); full suite 528 passed.

## Groups of g1 (11 groups x 10 seeds = 110 runs, each at its own tuned config)
References: **A** arm A tuned (t22), **A2** a second tuning (t23, gives the re-tuning shift), **S** the shallow network tuned. Selective backward pass: **S30**, **S50** (A's hyperparameters, kept fraction 0.3 / 0.5, no warm-up), **TS30** (tuned at 0.3), **SBT** Selective-Backprop tuned. Study 1: **D** (meeting loss), **B** (deep supervision). Study 1b: **M1m**, **M1f**.

## Rules (fixed before any run; the same as the docstring of `exploratory/setting.py`)
FLOPs to the two targets (rule `two` of D-018, misses charged the whole run), paired change of the mean, 95% bootstrap interval. S30, S50, TS30, D and B against A: the margin rule of D-019 (15%; interval excludes 0; gain larger than the re-tuning shift of A, rule `max_gain`; both targets agree) with the reach condition (a positive verdict needs at least 8 of 10 seeds at BOTH targets); FAILS TO REACH below 5 of 10 seeds at the low target; the whole comparison is VOID if A fails. S30 also against SBT (no shift). Study 1b: the verdicts of `exploratory/meetnet.py` against A and S. Final accuracy against A is reported, never deciding. Eleven groups give many comparisons: a HOLDS is a candidate for a confirmatory run, never a claim.

## Known risks
1. CIFAR-10 validation accuracy of a flattened-pixel MLP peaks early and may then fall (overfitting), so a run can reach a target and lose it; `final accuracy` is the mean of the last 5 evaluations and the crossing rule `two` handles only the first part. 2. The targets come from a probe with an untuned A (the MNIST-tuned configuration) and could be easy or hard for tuned A; with a 5,000-image validation set the standard error of an accuracy near 0.5 is about 0.7 points, larger than the 0.5-point step between the two targets. The paired design and the shared validation set make the comparison between arms fine, the targets themselves are only relative. 3. One tuning per arm; only large effects are detectable. 4. Roughly three times the cost per step of the 784-input MLP (first layer 786k against 201k multiply-adds), so the tuning is slow (see below).

## Commands, in order (repository root, the virtual environment active; one at a time, each after the previous one has finished)
```
git am setting-cifar-mlp.patch
python -m pytest -q                                          # 528 passed
python scripts/verify_regression.py --new-log                # src changed (DR-031); real MNIST
python scripts/probe_dataset.py --dataset cifar10 --workers 3 --threads 1     # downloads CIFAR-10 (about 170 MB); fixes the targets
git add -A && git commit -m "probe and targets for cifar10 (D-035)"
nohup python scripts/run_sweep.py --tag t22 --arms g_base g_sb g_meet g_deepsup g_shallow g_mn_match g_mn_fwd g_sel30 --seeds 22000 22001 --workers 4 --threads 1 > t22.log 2>&1 &
```
When `t22.log` shows 400/400:
```
nohup python scripts/run_sweep.py --tag t23 --arms g_base --seeds 23000 23001 --workers 4 --threads 1 > t23.log 2>&1 &
```
When `t23.log` shows 50/50:
```
python scripts/analyze.py select --tag t22 --write-configs     # no "incomplete trials" line may appear; paste the output
python scripts/analyze.py select --tag t23 --write-configs
git add -A && git commit -m "tuned configs t22, t23 (DR-031)"
python scripts/run_setting.py --tag g1 --write-configs
git add -A && git commit -m "g1 configs (DR-031)"
python scripts/run_setting.py --tag g1 --dry-run               # 110 runs, 0 done
nohup python scripts/run_setting.py --tag g1 --workers 4 --threads 1 > g1.log 2>&1 &
python scripts/run_setting.py --tag g1 --analyze-only          # when g1.log is finished
git add -A && git commit -m "g1 results" && git push
```
Estimated time (an extrapolation, not a measurement): the MNIST tuning ran about 1.2 runs per minute with 4 workers; with about three times the cost per step, t22 (400 runs) takes roughly 9 to 12 hours, t23 about 1 hour, g1 about 3 hours, the probe 15 to 30 minutes. If the first runs of t22 are much slower, tell me and the arms can be split into several `run_sweep.py` calls with the same tag (finished runs are skipped).

## After the runs
E-043 (probe and tunings), E-044 (g1), findings in `docs/FINDINGS.md`, claims only through `paper/CLAIMS.md` with a drift entry; then the CIFAR-10 small CNN.
