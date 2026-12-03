# prereg-v5: confirming deep supervision against the better-tuned baseline on CIFAR-10

Status: built 2026-12-04, not yet run | Type: confirmatory once locked (D-015, D-038) | Plan: `configs/prereg_v5_plan.yaml` | Hypotheses: H14, H15 (`docs/HYPOTHESES.md`) | Follows: F-038, F-040 (exploratory, setting studies 3 and 4)

## What is tested
Whether deep supervision (arm B: an auxiliary loss on the middle state, tuned) reaches the CIFAR-10 targets with fewer FLOPs than the baseline A **at its second, better tuning (A2)** on fresh seeds, without losing accuracy. H14: the 4-layer MLP on flattened pixels (targets 0.53 / 0.535, seeds 3300 to 3319). H15: the small plain CNN (targets 0.63 / 0.635, seeds 3400 to 3419). The settings are analysed separately.

Why A2 is the reference: in the exploratory runs B looked like -20% to -26% FLOPs against the first tuning A, but only -11.5% / -12.7% (MLP) and -5.6% / -7.6% (CNN, interval including zero) against A2, and the first tuning of A on the CNN was weak (re-tuning shift 17% / 20%). A gain over a weak reference is not a gain.

## Groups (6 x 20 = 120 runs)
Per setting: A2 (reference), B (primary), A (the first tuning of A, descriptive). All at the tuned configs of tags t22 to t25 (named in the plan); no derived configs.

## Rules (locked by the tag; full text in H14, H15 and `src/prereg5.py`)
D-019 margin rule on the FLOPs to both targets, margin **5%**, 97.5% intervals (two comparisons), **no re-tuning shift**; a positive verdict also needs B to reach both targets in at least 16 of 20 seeds and the final accuracy of B minus A2 to have its interval's lower end above -0.3 points.

## Power (scripts/prereg5_power.py, exploratory, run on the 10 exploratory seeds before the plan was fixed)
Resampling the 10 seeds of g1 and h1 up to N seeds, effect taken as observed (selected, so an upper bound), margin 5%, 97.5% intervals:

| setting | observed B / A2 (low, high target) | P(supported) N=10 / 20 / 30 / 40 |
|---|---|---|
| H14 MLP | 0.885 / 0.873 | 0.89 / 1.00 / 1.00 / 1.00 |
| H15 CNN | 0.944 / 0.924 | 0.11 / 0.22 / 0.38 / 0.47 |

H14 is well powered at 20 seeds. **H15 is not**: its observed gain is at the margin, so even 40 seeds would support it less than half the time. It is run with 20 seeds because more would cost 50% to 100% more CNN time (about 1 to 2.5 hours) for a modest gain in power; the useful outcome is a precise interval, and an "inconclusive" is the expected most likely verdict. Say so in the write-up whichever way it falls.

## What this does not settle
B has had one tuning, A two (A2 is the better). A symmetric answer to "is B's gain a tuning artifact" needs a second tuning of B and a third of A (about 3 to 4 hours of tuning for the two CIFAR settings, from the speed of t25); it is the next step if H14 is supported, and is not part of this plan (D-038, alternative 2). A supported H14 would be scoped to this MLP on flattened CIFAR-10, one tuning of B, FLOPs not wall-clock time.

## Commands, in order (repository root; one at a time)
```
git am prereg-v5.patch                        # this patch: plan, src/prereg5.py, analysis script, tests, H14 and H15, D-038, DR-034, this note (one commit)
source .venv/bin/activate
python -m pytest -q                           # 579 passed
git status                                    # clean
python scripts/run_final.py --plan configs/prereg_v5_plan.yaml --dry-run     # "6 groups, 120 runs"; the lock check is allowed to fail in a dry run
git tag prereg-v5                             # THE LOCK: on the commit that holds H14, H15, the plan and src/prereg5.py
git push origin main prereg-v5
nohup python scripts/run_final.py --plan configs/prereg_v5_plan.yaml --workers 3 --threads 1 > prereg5.log 2>&1 &
```
`run_final.py` refuses to start if a locked path differs from the tag. The runs go seed-major, so the MLP seeds (3300 to 3319) finish first and the CNN seeds (3400 to 3419) after. Estimated time (from the measured speed of E-046: about 2.2 minutes of wall time per CNN run with 3 workers, so 60 CNN runs are about 2.5 hours; the MLP runs are cheaper, perhaps 0.5 to 1 hour; B is a little slower than A): **about 3 to 4 hours in all**. A partial look at the MLP while the CNN runs: `python scripts/analyze_prereg5.py --setting G` (descriptive until both are done). When `prereg5.log` is finished:
```
python scripts/analyze_prereg5.py | tee prereg5_analysis.txt
git add -A && git commit -m "prereg-v5 results" && git push origin main
```
Do not add seeds, groups or settings after seeing a result. If a run fails, rerun the same command (resumable). Everything after the tag that touches `src/`, the plan, the six tuned files named in the plan, the two target files, `docs/HYPOTHESES.md` or `docs/METHOD.md` is post-hoc and needs a drift entry.

## Known risks
1. The CNN runs dominate the time (about 2.5 hours). 2. Fresh seeds may give a smaller gain than the selected exploratory ones; that is what the test is for. 3. FLOPs, not wall-clock time (B adds an auxiliary head; its extra cost is counted by `src/flops.py`). 4. H15 is likely inconclusive (power about 0.2).
