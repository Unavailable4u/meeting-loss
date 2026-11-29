# prereg-v4: confirming the selective backward pass at kept fraction 0.3 on Fashion-MNIST

Status: run 2026-11-29 (E-040, F-036): H11 supported, H12 refuted, H13 supported | Type: confirmatory (D-015, D-034) | Plan: `configs/prereg_v4_plan.yaml` | Hypotheses: H11, H12, H13 (`docs/HYPOTHESES.md`) | Follows: F-035 (exploratory, setting study 2)

## What is tested
Whether S30 (selective backward pass, 30% of the rows by loss, no warm-up, A's Fashion-MNIST hyperparameters) reaches 0.885 and 0.89 validation accuracy with fewer FLOPs than the tuned baseline A on **fresh seeds** (2700 to 2719, 20 paired seeds), without losing accuracy (H11, primary), and whether it also beats the tuned one-hidden-layer network (H12) and Selective-Backprop tuned (H13). In setting study 2 S30 was -33% / -38% against A on 10 seeds, but the fraction was chosen after S20 failed, so the exploratory number is a selected one.

## Groups (7 x 20 = 140 runs)
A (reference of H11), **S30** (primary), S (shallow tuned, reference of H12), SBT (reference of H13), A2 (re-tuning shift), S50 and S20 (descriptive: the other fraction that worked, and a replication of the plateau of F-033).

## Rules (locked by the tag; full text in H11 to H13 and `src/prereg4.py`)
D-019 margin rule on the FLOPs to both targets, 98.33% intervals (three comparisons); **plus** a reach condition (S30 reaches both targets in at least 16 of 20 seeds) for every positive verdict and, for H11, accuracy non-inferiority (final accuracy of S30 minus A, lower end of the paired interval above -0.3 points); shift of A by rule `max_gain` from A2. The two extra conditions come from E-037: charging misses the whole run can fake a gain, and a cheaper arm that plateaus lower is not a better arm. Expected outcome (written before the runs): H11 supported, H13 supported, H12 not supported.

## Commands, in order (repository root; one at a time)
```
git am f2-results-writeup.patch               # if not applied yet
git am deep-and-prereg4.patch                 # this patch: prereg-v4 and the deep MLP study, one commit (both change src/, so both must be in before the lock)
python -m pytest -q                           # 477 passed
python scripts/verify_regression.py           # DR-026: train.run changed; must print PASS (bit-identical); it writes a log
git add -A && git commit -m "verify_regression after DR-026: PASS"
python scripts/make_prereg4_configs.py        # prints "exists and matches" three times (the configs are in the patch)
git status                                    # clean
git tag prereg-v4                             # THE LOCK: on the commit that holds H11 to H13, the plan, the configs and src
git push origin main prereg-v4
nohup python scripts/run_final.py --plan configs/prereg_v4_plan.yaml --workers 4 --threads 1 > prereg4.log 2>&1 &
```
`run_final.py` refuses to start if the working tree differs from the tag in a locked path. Estimated time at the earlier speed: about 3 hours (140 runs; SBT is the slow arm). When `prereg4.log` is finished:
```
python scripts/analyze_prereg4.py | tee prereg4_analysis.txt
git add -A && git commit -m "prereg-v4 results" && git push origin main
```
Do not add seeds, groups or fractions after seeing the result. If a run fails, rerun the same command (resumable). Everything after the tag that touches `src/`, the plan, `configs/prereg_v4`, the four tuned files named in the plan, `docs/HYPOTHESES.md` or `docs/METHOD.md` is post-hoc and needs a drift entry; the deep-MLP study writes only new tuned files and results, which the lock does not list. Paste `prereg4_analysis.txt` to me: the write-up (E-040, F-036, statuses of H11 to H13, C-24) is done only from it.

## Known risks
1. SBT is slow and dominates the time. 2. Fresh seeds may give a smaller gain than the selected exploratory ones; that is what the test is for. 3. FLOPs, not wall-clock time. 4. H12 is expected to fail: it is included because the shallow network is the strongest cheap alternative and the question deserves a pre-registered answer.
