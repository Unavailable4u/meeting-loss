# Setting study 4: the method families with a small CNN on CIFAR-10 images (tag h1)

Status: built 2026-12-01 | Type: exploratory (D-015) | Decision: D-037 | Drift: DR-033 | Follows: setting studies 3 and 3b (CIFAR-10 flattened pixels, F-038, F-039)

## Why
On flattened pixels the MLP fits only about 54% of CIFAR-10 and the selective backward pass failed, because choosing rows by loss lowers the accuracy (random rows at the same cost ended 15.8 points higher). A CNN fits CIFAR-10 much better, so it tests the hypothesis that the selective backward pass needs a network that fits most rows. Deep supervision (B) was the one positive result on flattened pixels; the CNN tests it on a second network.

## The network (`src/convnet.py`)
Input: the flattened CIFAR-10 image of the loader (reshaped by the first operation). conv 3x3 (3 to 8 channels, stride 1) - act - conv 3x3 (8 to 16, stride 2) - act - conv 3x3 (16 to 32, stride 2) - act - Flatten - Linear(2048, 128) = the middle state h (pre-activation) - act - Linear(128, 256) - act - Linear(256, 10). 0.30 M parameters, about 0.8 MFLOPs per image for forward plus backward (the MLP of g1: 0.86 M parameters). No pooling, no normalization layer, default initialization. `low` ends at h and `up` starts after it, so `compute_losses` serves arms A, B (deep supervision at h) and D (meeting loss at h) unchanged. The selective backward pass is written by hand for this network (linear layers by matrix products, convolutions by `aten.convolution_backward`), equals autograd to 1e-6 (`tests/test_cnn.py`), and its FLOPs are counted by the same counter (S at 0.3 costs 55% of arm A's step, at 0.5 68%).

## Groups of h1 (7 groups x 10 seeds = 70 runs, seeds 3200 to 3209)
References: **A** (arm A tuned, t24), **A2** (a second tuning, t25: the re-tuning shift). Study 1: **D** (meeting loss), **B** (deep supervision), both tuned (t24). Study 2: **S30**, **S50** (selective backward pass at kept fraction 0.3 / 0.5, no warm-up, A's hyperparameters), **R30** (30% random rows: the control).

## Rules (fixed before any run; the docstring of `exploratory/setting.py`)
FLOPs to the two targets (rule `two`, misses charged the whole run), paired change of the mean, 95% bootstrap interval. S30, S50, R30, D and B against A: the margin rule of D-019 (15%; interval excludes 0; gain larger than the re-tuning shift, `max_gain`; both targets agree) with the reach condition (a positive verdict needs at least 8 of 10 seeds at BOTH targets); FAILS TO REACH below 5 of 10 seeds at the low target; the whole comparison is VOID if A fails. Selection or rows: R30 against S30 on mean final accuracy (0.3 points). Accuracy against A is reported, never deciding. Five comparisons: a HOLDS or HELPS is a candidate for a confirmatory run, never a claim.

## Not run (D-037)
The meeting network and its shallow control (MLP constructions), Selective-Backprop, and a tuned selective arm. `c_sel30` is defined in `src/sweep.py`: if S30 reaches the targets in some seeds, a follow-up tag tunes it.

## Known risks
1. The targets come from a probe with the MNIST-tuned arm A, as in every setting; tuned A may reach much higher, so the targets may be easy, which compares FLOPs to a low accuracy. 2. One tuning per arm, 25 trials, 2 selection seeds (thin on CIFAR-10 in g1: only 0 to 5 of 25 trials reached the selection target); only large effects are detectable. 3. The CNN is small by design (0.30 M parameters, about 65% accuracy expected): a larger CNN may behave differently. 4. Long: see below.

## Commands, in order (repository root, the virtual environment active; one at a time, each after the previous one has finished)
```
git am <g2 write-up patch>            # if not applied yet
git am setting-cifar-cnn.patch
python -m pytest -q                                          # 562 passed
python scripts/verify_regression.py --new-log                # src changed (DR-033); real MNIST
python scripts/probe_dataset.py --dataset cifar10cnn --workers 3 --threads 1     # fixes the targets; no download needed
git add -A && git commit -m "probe and targets for cifar10cnn (D-037)"
nohup python scripts/run_sweep.py --tag t24 --arms c_base c_deepsup c_meet --seeds 24000 24001 --workers 4 --threads 1 > t24.log 2>&1 &
```
When `t24.log` shows 150/150:
```
nohup python scripts/run_sweep.py --tag t25 --arms c_base --seeds 25000 25001 --workers 4 --threads 1 > t25.log 2>&1 &
```
When `t25.log` shows 50/50 (the selection target is the dataset's high target; paste the output of both select commands before committing):
```
python scripts/analyze.py select --tag t24 --write-configs
python scripts/analyze.py select --tag t25 --write-configs
git add -A && git commit -m "tuned configs t24, t25 (DR-033)"
python scripts/run_setting.py --tag h1 --write-configs
git add -A && git commit -m "h1 configs (DR-033)"
python scripts/run_setting.py --tag h1 --dry-run               # 70 runs, 0 done
nohup python scripts/run_setting.py --tag h1 --workers 4 --threads 1 > h1.log 2>&1 &
python scripts/run_setting.py --tag h1 --analyze-only          # when h1.log is finished
git add -A && git commit -m "h1 results" && git push
```
## Time (an extrapolation, not a measurement)
In a benchmark here (2 CPU cores, one step with the optimizer) the CNN takes 3.7 times as long per step as the CIFAR-10 MLP (24 ms against 6.5 ms). The MLP runs of t22, t23 and g1 (560 runs) took about 19 hours on your machine, so about 2 minutes of wall time per run at 4 workers. That gives about 7 minutes per CNN run: t24 (150 runs) about 17 hours, t25 (50 runs) about 6 hours, h1 (70 runs) about 8 hours, the probe about 25 minutes: roughly **32 hours** in all. A machine with a GPU would be much faster (the scripts take `--device`). If the first runs of t24 are much slower than this, stop and tell me; the options are fewer trials (a non-protocol tuning, written as a drift entry first) or a smaller or shorter run.

## After the runs
E-046 (probe and tunings), E-047 (h1), findings in `docs/FINDINGS.md`, claims only through `paper/CLAIMS.md` with a drift entry.
