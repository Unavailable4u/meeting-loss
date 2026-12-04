# prereg-v6: the symmetric re-tuning of deep supervision (B) and the baseline (A) on CIFAR-10

Status: built 2026-12-04, not yet run | Type: confirmatory once locked (D-015, D-039) | Plan: `configs/prereg_v6_plan.yaml` | Hypotheses: H16, H17 (`docs/HYPOTHESES.md`) | Follows: E-048, F-041 (prereg-v5: H14 supported, H15 inconclusive)

## What is tested
prereg-v5 compared B with the second tuning of A (A2). B had one tuning, A had two, and the two tunings of A differ by 11% to 31% in FLOPs-to-target, about the size of B's gain. So the data cannot say whether B's gain is the loss or the luck of its tuning. This plan tunes each arm **three times independently** in each setting and compares the arms over their tunings, on fresh seeds.

| setting | A tunings | B tunings | seeds | targets | hypothesis |
|---|---|---|---|---|---|
| MLP on CIFAR-10 pixels | t22, t23, **t28** | t22, **t26**, **t27** | 3500 to 3519 | 0.53 / 0.535 | H16 |
| small CNN on CIFAR-10 | t24, t25, **t31** | t24, **t29**, **t30** | 3600 to 3619 | 0.63 / 0.635 | H17 |

Bold = new tuning (six passes of the unchanged protocol: 25 trials x 2 selection seeds x 3,000 steps, selection target = the dataset's high target; each tag draws its own trials and uses its own selection seeds, so the tunings are independent). 12 groups x 20 seeds = 240 runs.

## Rules (locked by the tag; full text in H16, H17 and `src/prereg6.py`)
Supported needs all of: (a) pooled gain, per seed the mean over an arm's three tunings, paired change at most -5% with a 97.5% interval excluding zero at both targets; (b) tuning-level guards, the median of B's tuning means at least 5% below the median of A's and at least 7 of the 9 (B tuning, A tuning) pairs favouring B, at both targets; (c) at least 80% of B's 60 runs reach both targets; (d) accuracy of B minus A with the interval's lower end above -0.3 points. Refuted if (a) is refuted at both targets. Reported and not decisive: the exact permutation p of the pair count (the smallest possible with 3 v 3 is 0.05), a hierarchical bootstrap that also resamples the tunings, the 3 x 3 matrix, the spread of the tunings, the replication of prereg-v5's comparison (B1 against A2) on the new seeds.

## Expectations (written before any tuning)
H16 probably supported (about 0.5 to 0.6): the pooled gain should be 10% to 15%, but one unlucky B tuning fails the guard (b). H17 harder (about 0.35 to 0.5): the tunings of A are far apart, so the pooled gain may be large while the guard (b) is the likely failure. If (a) holds and (b) fails, the honest reading is that part of H14's gain was the luck of B's tuning.

## What this does not settle
Three tunings per arm is the smallest number that gives a rank statistic at all, and the tuning noise is estimated from three draws; (b) is a guard, not a significance test. FLOPs, not wall-clock time; weak networks (54% and 66% accuracy); only the CIFAR-10 settings. The re-run of H15 on its own is not a separate plan: the replication of its comparison on 20 fresh seeds is reported here (descriptive); a pooled 40-seed H15 is not pre-registered.

## Commands, in order (repository root, `source .venv/bin/activate`; one at a time)
**1. Apply and push the rules first (they must be public before any new tuning runs):**
```
git am prereg-v6.patch
python -m pytest -q                           # 600 passed
git status                                    # clean
git push origin main
```
**2. The six tunings (about 10 to 11 hours; resumable: run the same command again if it stops).** Measured speed on your machine: about 2 minutes of wall time per run with 3 to 4 workers, so a 50-run tuning is about 1.6 hours (MLP) and 2 hours (CNN). One command, in order:
```
nohup bash -c 'for spec in "t26 g_deepsup 26000 26001" "t27 g_deepsup 27000 27001" "t28 g_base 28000 28001" "t29 c_deepsup 29000 29001" "t30 c_deepsup 30000 30001" "t31 c_base 31000 31001"; do set -- $spec; python scripts/run_sweep.py --tag $1 --arms $2 --seeds $3 $4 --workers 4 --threads 1 || exit 1; done' > tunings_v6.log 2>&1 &
```
`tail -3 tunings_v6.log` shows progress; each tag ends at 50/50.

**3. Select the winners (paste the six outputs to me before committing):**
```
for t in "t26 g_deepsup" "t27 g_deepsup" "t28 g_base" "t29 c_deepsup" "t30 c_deepsup" "t31 c_base"; do set -- $t; python scripts/analyze.py select --tag $1 --arms $2 --write-configs; done
git add -A && git commit -m "tuned configs t26 to t31 (DR-035)" && git push origin main
```
I will check that every tuning found a configuration that reaches the targets (a tuning where no trial reaches them is effectively untuned and would be a reason to stop and say so before the lock), then tell you to go on.

**4. The lock, then the runs (about 8 to 9 hours: 120 MLP runs at about 2 minutes, 120 CNN runs at about 2.4 minutes; seed-major, MLP seeds first):**
```
python scripts/run_final.py --plan configs/prereg_v6_plan.yaml --dry-run      # 12 groups, 240 runs
git tag prereg-v6                              # THE LOCK: on the commit that holds the six tuned configs, H16, H17 and the plan
git push origin main prereg-v6
nohup python scripts/run_final.py --plan configs/prereg_v6_plan.yaml --workers 3 --threads 1 > prereg6.log 2>&1 &
```
**5. When `prereg6.log` is finished:**
```
python scripts/analyze_prereg6.py | tee prereg6_analysis.txt
git add -A && git commit -m "prereg-v6 results" && git push origin main
```
`python scripts/analyze_prereg6.py --setting G` gives a partial, descriptive look at the MLP while the CNN runs. Do not add seeds, groups or tunings after seeing a result; a failed run is rerun with the same command. After the tag, any change to `src/`, the plan, the twelve tuned files, the two target files, `docs/HYPOTHESES.md` or `docs/METHOD.md` is post-hoc and needs a drift entry.

## Known risks
1. Total wall time about 19 to 20 hours. 2. A new tuning may be weak (few trials reach the targets); step 3 is the check. 3. The tuning-level guard (b) can fail even when B is better on average; that is the point of it, and the result is then reported as inconclusive. 4. H17 is the likelier of the two to be inconclusive.
