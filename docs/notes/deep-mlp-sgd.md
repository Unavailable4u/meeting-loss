# Check C, built: the three method families on a deep plain MLP trained with SGD

Status: probe run (E-041): depth 10, premise MET; tuning and comparison pending | Type: exploratory (D-015) | Decision: D-033 | Drift: DR-026 | Follows: `mechanism-c-deep-network-sgd.md` (the plan of check C), setting study 1 and 2 (F-033, F-035) | Setting study order: Fashion-MNIST (done), **deep plain MLP with SGD (this)**, CIFAR-10 flattened pixels, CIFAR-10 small CNN

## Why
On MNIST and Fashion-MNIST a single hidden layer equals the 4-layer MLP (F-032, F-033), so the MLP is not capacity-limited and backprop is not weak there. Check C asks the question where backprop should be weak: a deep plain network (no residual connections, no normalization) trained with SGD and momentum, where the gradient reaching the first layers shrinks with depth. Does any of the three method families (Study 1 auxiliary losses B and D, Study 1b meeting network, Study 2 selective backward pass) help there?

## Phases and rules (all fixed before any run; code in `exploratory/deep.py`, tests in `tests/test_deep.py`)
**Phase 0, depth probe (tag mc0).** Arm A (relu, wd 1e-4, constant lr, SGD momentum 0.9, 3,000 steps) at depth {8, 10, 12, 14, 16, 24, 32} (10, 12, 14 added after the first probe, see below) x lr {0.01, 0.03, 0.1}, seeds 3100 and 3101: 24 runs, plus the first- and last-layer gradient norms of a 500-step run of each. **Depth rule:** the smallest depth at which some lr lets A reach 0.95 (rule `two`) in both seeds within 3,000 steps AND whose gradient-norm ratio first/last layer (mean over the two seeds at the cheapest such lr) is at most 0.1 (premise: backprop measurably weak). If no depth has the ratio, the deepest depth that reaches 0.95 is used and the premise is recorded as NOT MET; if none reaches 0.95 the outcome is STOP (report; targets are not weakened). The choice is written once to `configs/deep/depth.json`.
**Phase 1, tuning.** Arms of the chosen depth `dp<depth>_{base, deepsup, meet, sel30, mn_fwd}` (tag t20, selection seeds 20000 and 20001) and a second tuning of `dp<depth>_base` (tag t21, seeds 21000 and 21001): 25 trials x 2 seeds each, 3,000 steps, selection target 0.97, SGD momentum 0.9, lr log 1e-3 to 3e-1, wd log 1e-6 to 1e-3, act and schedule as usual; B tunes lam_aux and aux_sched, D lam_meet, lam_inv, warmup_steps, M mn_scale. S (kept fraction 0.3, no warm-up, top rows: the f2 winner) is **tuned**, not derived from A: under SGD the gradient divided by the batch size shrinks with the kept fraction, so A's learning rate does not carry over (it was scale-free under AdamW).
**Phase 2, comparison (tag c1).** Groups A, A2, B, D, S, M, seeds 2800 to 2809 (paired), targets 0.95 and 0.97, FLOPs to target (rule `two`, misses charged the whole run). Per target the margin rule of D-019 (15%, shift of A by rule `max_gain` from A2, both targets agree) **plus the reach condition** (a positive verdict needs at least 8 of 10 seeds at both targets). D (the check C rule, 97.5% intervals): SUPPORTED if D against A is positive at both targets and D against B is below 0 with its interval below 0 at both targets; REFUTED if D against A is negative at both targets; else INCONCLUSIVE. B, M against A: HELPS / NO HELP / INCONCLUSIVE; S against A: HOLDS / DOES NOT HOLD / INCONCLUSIVE. A group reaching the low target in fewer than 5 of 10 seeds: FAILS TO REACH; if A does, the comparison is VOID. Nothing here is a claim: confirmation needs a locked plan on fresh seeds.

## First probe result and amendment (DR-029)
First probe (depths 8, 16, 24, 32; lr 0.01, 0.03, 0.1; seeds 3100, 3101): depth 8 reaches 0.95 in both seeds at every lr (best lr 0.03, final accuracy 0.973, 115 GFLOPs) but its first/last-layer gradient ratio is 1.66 (0.28 at lr 0.01, 2.1 at lr 0.1): backprop is not weak there. Depths 16, 24 and 32 stay at chance (accuracy 0.104 to 0.110, loss does not move) at every lr, ratio about 1e-4 or smaller. The rule gave depth 8, premise NOT MET. Because the candidates jumped over the interesting zone, the researcher chose to probe the depths 10, 12 and 14 with the same rule (post-hoc, disclosed in DR-029). If one of them has a ratio of at most 0.1 and reaches 0.95, it is chosen (smallest such); if none does, depth 8 stays, premise NOT MET, and the study continues as pre-written or is stopped on the researcher's call.
**Extended probe result (E-041): depth 10, lr 0.03, ratio 0.038, premise MET.** Depth 10 trains only at lr 0.03 (not at 0.01 within 3,000 steps, one of two seeds at 0.1); depths 12 and above stay at chance. So A sits on the edge of trainability at the chosen depth: expect few of the 25 tuning trials of each arm to train, read the reach counts before the FLOPs, and note that a method that moves the edge shows it as reaching where A does not.

## Cuts from the plan of check C (stated, not hidden)
The exact-gradient control F' and SB are not run on the deep net (the note's minimal set was A, B, D, F'); the meeting network and the selective backward pass were added because the setting study asked for all three families. One depth, one width (128), one activation (relu) are used after the probe. If D and B give nothing, F' is the next arm to add.

## What is built (DR-026)
`src/deepnet.py` (`DeepMLP`, `make_model`), the `optimizer: sgd` option and `make_model` in `src/train.py`, `_selective_step_deep` in `src/selective.py`, `dims` from `depth`/`width` in `src/meetnet.py`, sweep arms `dp<depth>_*` in `src/sweep.py`; `exploratory/deep.py`, `scripts/run_depth_probe.py`, `scripts/run_deep.py`, `tests/test_deep.py` (27 tests). Without the keys `depth` and `optimizer` every old path is unchanged (test `test_default_paths_unchanged`; `verify_regression`).

## Known risks
1. SGD may not train the deeper nets in 3,000 steps with default initialization: the probe decides, and STOP is a result. 2. The depth rule picks the smallest depth with a small ratio; the effect of a method may differ at other depths. 3. Tuning noise on a harder objective may be large (16 to 27% on MNIST); A2 measures it. 4. Ten seeds and four comparisons: exploratory. 5. Coupled L2 weight decay under SGD differs from AdamW's decoupled decay.

## Premise at the tuned configs (descriptive, added after tuning)

The depth probe measured the gradient-norm ratio with relu; tuning then chose tanh for most arms. `scripts/deep_grad_ratio.py` repeats the same measurement (500 steps, mean over steps 100 to 500, probe seeds 3100, 3101) at the tuned lr, weight decay, activation and schedule of every group of c1 that has a deep MLP, with the arm set to `base`. It decides nothing and changes no rule; it only tells how to read c1 if a tuned tanh network is not weak-backprop (ratio above 0.1). Output `results/processed/deep_grad_ratio.csv`. Run it before or after c1 (it does not touch c1 files).

## c1 result (2026-11-30, E-042, F-037)
S HOLDS (-43% / -47%), M HELPS (-34% / -27%, equal-cost node), B INCONCLUSIVE, D REFUTED (+130% / +83%). The premise was not met at the tuned settings (DR-030).

## Commands, in order (repository root; one at a time, each after the previous one has finished)
Phase 0 (first probe done; the extended probe, 18 new runs, about 15 minutes):
```
python scripts/run_depth_probe.py --write-configs                 # adds the configs of depths 10, 12, 14 only
git add -A && git commit -m "extended depth probe configs (DR-029)"
python scripts/run_depth_probe.py --workers 4 --threads 1 | tee probe_deep2.log    # 18 new runs; prints the table and the rule; paste it to me
```
If the rule's choice differs from the depth in `configs/deep/depth.json`, the script says so and does not overwrite; then:
```
python scripts/run_depth_probe.py --analyze-only --replace-depth    # keeps the first file as depth_first_rule.json
git add -A && git commit -m "extended depth probe results, depth fixed (DR-029)"
```
The last lines name the depth D and the five arms. Phase 1, about 4 hours (replace `<D>`):
```
nohup python scripts/run_sweep.py --tag t20 --arms dp<D>_base dp<D>_deepsup dp<D>_meet dp<D>_sel30 dp<D>_mn_fwd --seeds 20000 20001 --workers 4 --threads 1 > t20.log 2>&1 &
```
then, when t20 shows 250/250:
```
nohup python scripts/run_sweep.py --tag t21 --arms dp<D>_base --seeds 21000 21001 --workers 4 --threads 1 > t21.log 2>&1 &
python scripts/analyze.py select --tag t20 --target 0.97 --write-configs    # no "incomplete trials" line may appear
python scripts/analyze.py select --tag t21 --target 0.97 --write-configs
git add -A && git commit -m "tuned configs t20, t21 (DR-026)"
```
Phase 2, about 1 hour:
```
python scripts/run_deep.py --tag c1 --write-configs
git add -A && git commit -m "c1 configs (DR-026)"
python scripts/run_deep.py --tag c1 --dry-run                                     # 60 runs, 0 done
nohup python scripts/run_deep.py --tag c1 --workers 4 --threads 1 > c1.log 2>&1 &
python scripts/run_deep.py --tag c1 --analyze-only
git add -A && git commit -m "c1 results" && git push -u origin HEAD:main
```
**Do not run the deep study while the prereg-v4 confirmatory runs are going on the same machine** (it would slow both and mixes the timing of the logs); the confirmatory run goes first (`docs/notes/prereg-v4.md`). Tuned configs of t20 and t21 may be added after the tag `prereg-v4` (the lock lists the tuned files one by one); `src/` may not be changed after that tag.
