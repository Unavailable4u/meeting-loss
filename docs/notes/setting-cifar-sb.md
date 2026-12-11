# Setting study 4b: Selective-Backprop tuned on the CIFAR-10 CNN (tuning tag t32, setting tag h2)

Status: built 2026-12-10 | Type: exploratory (D-015) | Decision: D-047 | Drift: DR-044 | Follows: E-052 part 1 (SB untuned on the CNN), setting study 4 (h1)

## Why
D-044 found that Selective-Backprop's percentile rule, with arm A's hyperparameters, learns on the 8-channel CNN but needs 2.3 to 4.4 times A's FLOPs. That was untuned. On every other setting SB was tuned (t11, t17, t22). This study tunes it on the CNN in the same way and compares it with A on the h1 seeds, so that "the published method does not save FLOPs on this network" is either supported by a tuned arm or withdrawn.

## What is run
- **Tuning t32**: sweep arms `c_sb` (beta 2.0, history 1,024) and `c_sb1` (beta 1.0), search space of arm A (lr, wd, act, lr_schedule), 25 trials, 2 selection seeds (32000, 32001), 3,000 steps, selection target 0.635, score = FLOPs of the released algorithm with every selection forward pass charged. 100 runs.
- **Final h2**: groups SBT2 and SBT1 (tuned configs of t32) on seeds 3200 to 3209, the seeds of h1; the references A, A2, S30, R30 are the h1 runs. 20 runs.
- **Rules** (D-047, fixed before any run): margin rule of D-019 against A per target (point change <= -15%, interval excludes 0, gain above the re-tuning shift of A, both targets agree) with the reach condition (at least 8 of 10 seeds reach both targets); HOLDS / DOES NOT HOLD / INCONCLUSIVE; FAILS TO REACH below 5 of 10 seeds at the low target; VOID if A fails; final accuracy against A reported, never deciding. SBT2 is the primary group. A single HOLDS is a candidate for a confirmatory run, never a claim.

## The `src/` change (DR-044)
`run_sb` builds the CNN when the config says `dataset: cifar10cnn` (`src.sb.sb_model`); MLP runs are unchanged (a test; the MNIST Selective-Backprop log is identical before and after, checked in the sandbox).

## Commands, in order (repository root, the virtual environment active; one at a time, each after the previous one has finished)
```
git am sbtuned.mbox
python -m pytest -q                                          # 617 passed
python scripts/verify_regression.py                          # src changed (DR-044); real MNIST; the sandbox's rerun differs from your logs (hardware), so this check is yours
nohup python scripts/run_sweep.py --tag t32 --arms c_sb c_sb1 --seeds 32000 32001 --workers 4 --threads 1 > t32.log 2>&1 &
```
When `t32.log` shows 100/100 (paste the output of the select command before committing):
```
python scripts/analyze.py select --tag t32 --write-configs
git add -A && git commit -m "tuned configs t32 (D-047, DR-044)"
python scripts/run_setting.py --tag h2 --write-configs
git add -A && git commit -m "h2 configs (D-047)"
python scripts/run_setting.py --tag h2 --dry-run               # 20 runs, 0 done
nohup python scripts/run_setting.py --tag h2 --workers 4 --threads 1 > h2.log 2>&1 &
```
When `h2.log` is finished:
```
python scripts/run_setting.py --tag h2 --analyze-only          # prints the report, writes results/processed/setting_h2.csv
git add -A && git commit -m "h2 results" && git push
```
Then send me `t32.log`, the output of the select command and the output of the analyze command (or the pushed commit); I write E-054, F-047, C-46 and the report section.

## Time
Estimated from the h1 timings (about 2.2 minutes per run with 3 runs in parallel for arm A): Selective-Backprop does one more forward pass over each batch, so about 3 to 5 minutes per run; t32 about 1.5 to 2 hours with 4 workers, h2 about 25 to 40 minutes. A smoke run of both arms in the sandbox (100 steps) took about 6 seconds per run.

## Known risks
1. The reading is against A tuned once (t24) with a re-tuning shift from t25; SB gets one tuning of 25 trials. 2. beta is not searched (the method's own knob; D-025); beta 1 is a second arm. 3. Selection forward passes are charged without caching (`flops`), the conservative accounting of every other setting. 4. If the t32 winners miss the target in some tuning seeds, the select output says so; read it before committing the configs.


## Addendum 2026-12-11: post-hoc group SBT2b (tag h3, D-048, DR-045)
After E-054 (D-047 did not say what the winner is when no tuning trial reaches the target; the beta-2 pick was arbitrary among 25 failures) the researcher asked for one extra, **post-hoc** group: the best beta-2 tuning trial by late validation accuracy (trial 9 of t32, late validation accuracy 0.613). Its configuration was generated from the committed sweep logs (`scripts/write_trial_config.py --tag t32 --arm c_sb --trial 9 --label c_sb09`) and committed with the patch, together with `configs/setting/h3_SBT2b.yaml`. Rules: those of D-047; labelled post-hoc everywhere.

Commands (repository root, virtual environment active):
```
git am sbtuned-posthoc.mbox
python -m pytest -q                                           # 618 passed
python scripts/run_setting.py --tag h3 --dry-run              # expect 10 runs, 0 done
nohup python scripts/run_setting.py --tag h3 --workers 4 --threads 1 > h3.log 2>&1 &
```
When `h3.log` is finished:
```
python scripts/run_setting.py --tag h3 --analyze-only         # prints the report, writes results/processed/setting_h3.csv
git add -A && git commit -m "h3 results (D-048, post-hoc)" && git push
```
Ten runs of Selective-Backprop on the CNN (beta 2), about 15 to 25 minutes with 4 workers (the 20 runs of h2 took roughly twice that).
