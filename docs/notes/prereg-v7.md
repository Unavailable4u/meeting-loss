# prereg-v7 (DRAFT): do the CIFAR-10 findings hold on a ResNet-class network?

Status: **design approved 2026-12-29 (section 12), not yet locked, no code written** | Type: confirmatory once locked (D-015) | Decision: D-049 (proposed) | Drift: DR-046 | Follows: C-39, C-43 to C-46, F-044 to F-047 | Needs the researcher's approval of everything marked **[DECIDE]** (collected in the last section) before `docs/HYPOTHESES.md` is touched or any code is written.

## 1. The question
Every CIFAR-10 result so far comes from networks that reach 54% (MLP) to 66% (CNN) accuracy. On them the selective backward pass (top-k loss rows, S30) fails, random rows beat it (C-39), Selective-Backprop does not save FLOPs even when tuned (C-46: +78% to +81% at half the rows kept), the highest-loss rows are not noise-like (C-45) and deep supervision wins (C-36, C-37). A reader can say: "these are weak networks". This plan runs the same arms on residual networks that reach 85% or more, so that the CIFAR-10 chapter is not limited to weak networks.

The researcher's choices (2026-12-11): a GPU on a friend's machine (RTX 5060); **both normalisations as two networks**; **all arms**; plan first, nothing locked.

## 2. The two networks (**[DECIDE]** sizes)
- **R-GN** and **R-BN**: the same post-activation ResNet of the "ResNet-20" family: a 3x3 stem convolution (16 channels), three stages of 3 basic blocks (two 3x3 convolutions each, ReLU, identity shortcut; at stage changes stride 2 and a 1x1 convolution shortcut), widths 16-32-64, global average pooling, one linear layer; about 0.27 M parameters and about 41 MFLOPs per image (forward). R-GN uses `GroupNorm(groups=8)` (per-row statistics) after every convolution, R-BN uses `BatchNorm2d`. Everything else is identical; the pilot may widen both to 24-48-96 once, by the rule in section 8.
- Training recipe, identical for every arm and both networks: CIFAR-10 split 45,000 / 5,000 as before; channel-wise normalisation as before; **augmentation** random crop (padding 4) and horizontal flip, applied on the GPU per batch (the loss used by any selection is the loss of the augmented rows); AdamW, batch 128; horizon E epochs (about 351 steps per epoch), E fixed at the lock (section 8); validation every 50 steps; FLOPs by `src/flops.py` extended to the new layers (convolution, linear; normalisation, ReLU, additions and augmentation are not counted, as elementwise operations never were; wall-clock is the separate GPU-timing item).
- Why two: batch normalisation couples every row of the batch through the batch mean and variance, so a backward pass over a subset of the rows is not exact there. GroupNorm has no coupling, so on R-GN the selective pass is exact and the test is about the choice of rows alone. R-BN is the standard network, and its selective pass carries an approximation (section 3) that is controlled by an extra arm.

## 3. What has to be built (spec; tests first; `src/`, DR to follow at the lock)
1. `src/resnet.py`: the two networks, `make_model` dispatch, dataset names `cifar10resgn` and `cifar10resbn` (their own probes and targets, as `cifar10cnn`), GPU data path with augmentation, auxiliary-head hooks.
2. `src/selective.py`: backward rules per layer on the kept rows of the cached forward pass: convolution (exists), 1x1 and strided convolution, **GroupNorm** (per-row; exact), **BatchNorm with the batch statistics treated as constants in the backward** (`dx = gamma * rstd * dy`; `dgamma`, `dbeta` from the kept rows; this rule is an approximation of the exact BatchNorm gradient), ReLU (exists), **residual addition** (the gradient goes to both branches), global average pooling, linear (exists). The forward pass is over the whole batch (as for every selective arm), the backward pass over the kept rows only, no recomputation.
3. **Tests first** (`tests/test_resnet.py`, `tests/test_resnet_selective.py`): (a) kept = all rows: every parameter gradient equals autograd's to 1e-5, for R-GN; (b) kept = a subset: equals autograd of the mean loss over the same rows run as a batch of its own (valid for R-GN because nothing couples rows); (c) R-BN: the selective gradient equals autograd with the full-batch statistics detached, kept = all and kept = subset; (d) the FLOP counter equals an independent analytical count for A, S30 (forward on all rows plus 0.3 of the backward), B (extra heads), SB (selection forward passes); (e) the deep-supervision heads: gradient through the stage outputs equals autograd; (f) batch-sampling and seed determinism up to GPU non-determinism (documented); (g) selection passes of Selective-Backprop on R-BN use batch statistics without updating the running statistics.
4. **Control arm Ac (R-BN only):** arm A with the approximate BatchNorm backward on all rows. It separates the cost of the approximation from the effect of selection.
5. `src/sweep.py`: arms `rg_*` and `rb_*` for the two networks (base, deepsup, sb, sb1; Ac as `rb_basec`), the search space of arm A with `act` fixed to relu; **a rule for the all-trials-fail case** (the gap of D-047): if no trial reaches the selection target in any seed, the winner is the trial with the highest late validation accuracy (mean of the last 5 evaluations, averaged over the two selection seeds), ties by trial number; stated before any sweep.

## 4. Groups and arms (per network; the two networks are analysed separately, there is no pooled verdict)
| group | arm | hyperparameters | seeds |
|---|---|---|---|
| A1, A2, A3 | baseline | three independent tunings | 3900 to 3919 |
| B1, B2, B3 | deep supervision (heads after stages 1 and 2, B-paper schedule) | three independent tunings | same |
| S30 | selective pass, top 30% by loss, no warm-up | those of A1 | same |
| R30 | random 30% of the rows, same cost | those of A1 | same |
| SBT2, SBT1 | Selective-Backprop beta 2, beta 1 | own tunings (one each) | same |
| Ac (R-BN only) | A1's hyperparameters with the approximate BatchNorm backward on all rows | those of A1 | same |

10 groups per network (11 for R-BN), 20 seeds each: 200 + 220 = **420 final runs**. Tunings per network: A x3, B x3, SB2, SB1 = 8 tunings of 25 trials x 2 selection seeds = 400 runs, **800 tuning runs**; tags t33 to t39 (R-GN; SB2 and SB1 share one tag) and t40 to t46 (R-BN), selection seeds `NN000` and `NN001`. Probe seeds 3800 to 3802.

## 5. Hypotheses (drafts of H18 to H22; not yet in `docs/HYPOTHESES.md`) **[DECIDE]** thresholds
FLOPs-to-target at the two targets of the network (crossing rule `two`, misses charged the whole run), paired bootstrap over the 20 seeds, **99.2% percentile intervals** (alpha = 0.05 / 6 for the six comparisons H18a, H18b, H20a, H20b, H21a, H21b); a comparison is *supported* if its conditions hold at both targets.
- **H18a / H18b (selective pass).** On R-GN / R-BN, S30 reaches both targets in at least 80% of its 20 runs and needs at least **15%** fewer FLOPs than A, both against the pooled A (per seed the mean over A1 to A3) and against A1, whose hyperparameters it uses, with intervals excluding zero (refuted if the interval excludes every gain of 15%; otherwise inconclusive). On R-BN the reading is conditional on H22.
- **H19 (rows against number; evaluated on a network only if its H18 is supported).** S30 needs at least **10%** fewer FLOPs than R30. If H18 is not supported, R30 against S30 is reported (final accuracy, 0.3 points as in setting studies 2 to 4) but is not a hypothesis test.
- **H20a / H20b (Selective-Backprop).** SBT2 against the pooled A as H18 (15%, reach 80%, no condition on A1); SBT1 is reported alongside, not decisive.
- **H21a / H21b (deep supervision).** As H16 and H17 (D-039): pooled gain at most **-5%** with intervals excluding zero at both targets; tuning-level guard (median of B's three tuning means at least 5% below the median of A's, at least 7 of the 9 (B, A) tuning pairs favouring B); at least 80% of B's 60 runs reach both targets; final accuracy not worse than -0.3 points.
- **H22 (verification; R-BN only).** The approximate BatchNorm backward does not change what the network learns: Ac minus A1 in final accuracy has a paired interval inside **[-0.5, +0.5]** points. If it does not, S30 and R30 on R-BN are reported as confounded by the approximation and H18b / H19b are read with that caveat.
- Reported, never decisive: steps-to-target, FLOPs-to-target against the unpooled A tunings, the 3x3 pair matrix for B, exact permutation p of pair counts, final accuracies, the training-row fit and selection statistics of S30.

## 6. Expectations (written before anything is run)
These are probabilities of *supported*, not wishes. H18a 0.15 and H18b 0.10: on four earlier settings the selective pass lost on every CIFAR-10 network, and the residual network brings the fit of the training rows up but the explanation by noisy rows was not supported (F-046); a surprise would be informative. H19 follows H18. H20a 0.15, H20b 0.10 (tuned Selective-Backprop cost +80% on the CNN). H21a 0.35, H21b 0.30: deep supervision helped weak networks whose gradient signal in the middle was poor; residual connections and normalisation remove most of that, so the gain may shrink. H22 0.6. The most informative joint outcome is a *selective pass that works on R-GN and not on R-BN*, which would isolate the approximation; the second is *nothing works on either*, which would extend the CIFAR-10 chapter to 85%-accuracy networks.

## 7. Tuning protocol (unchanged, except where stated)
25 trials x 2 selection seeds, horizon E epochs, selection target = the network's high target, score = FLOPs of the released algorithm with every selection pass charged, winners by `analyze.py select`, the all-fail rule of section 3 item 5 (new, stated before any sweep); the search space of arm A with `act` fixed to relu (a deliberate difference: a tanh ResNet is not a ResNet); `beta` of Selective-Backprop fixed per arm (2.0 and 1.0), as in t32.

## 8. Phases and the lock
0. **Approval** of this plan (the researcher), then `docs/HYPOTHESES.md` gets H18 to H22 and `docs/DECISIONS.md` D-049 becomes *accepted*.
1. **Build** (section 3), tests first; a DR for the `src/` change; `pytest` green.
2. **Pilot** (exploratory; GPU): arm A with a fixed default recipe (AdamW lr 2e-3, wd 1e-4, cosine; written here, before the pilot), 3 seeds (3800 to 3802) per network at E in {15, 20, 30}; **E = the smallest value for which both networks reach a mean final validation accuracy of at least 0.85**; if neither reaches it at 30, widen both once to 24-48-96 and repeat; if they still do not, stop and report (no ResNet-class result is claimed). **Targets** by `targets_from_plateau` (src/datasets.py) from the plateau of the pilot at the chosen E, as for every dataset, one probe per network, committed. Also recorded: seconds per run of every arm (to size the tunings), the largest batch of runs that share the GPU without slowing each other by more than 30%.
3. **Lock addendum** with E, targets, seed lists and the measured budget; `configs/prereg_v7_plan.yaml`, `src/prereg7.py` (the rules of section 5 as code), `tests/test_prereg7.py`; the tag `prereg-v7` on the commit that makes them public, **before any tuning run**.
4. **Tunings** (14 tags), the winners selected and committed; **finals** (420 runs); analysis exactly as coded at the lock; write-up (E, F, C, report chapter section).

## 9. Budget (estimates for an RTX 5060-class GPU; the pilot replaces them with measurements)
About 2 to 3 minutes per run at E = 20 for R-GN and R-BN (more for B and Selective-Backprop). 800 tuning runs + 420 final runs = 1,220 runs, about 40 to 60 GPU-hours in sequence, 20 to 35 hours with two or three processes sharing the GPU. If that is too long, the cheapest reductions (each stated here so that they are decisions, not accidents): two tunings per arm instead of three for H21 (drops its tuning-level guard to 3 of 4 pairs), 10 seeds instead of 20 for S30, R30, SB, Ac, SBT1 (not for A and B), R-BN only for H18, H20 and H22.

## 10. What this will not settle
One architecture family (ResNet-20-like, 0.27 M parameters, 15 to 30 epochs); accuracy 85% to 90%, not state of the art; two normalisations, not all; FLOPs, not wall-clock; the BatchNorm backward is an approximation (controlled by Ac); augmentation is not counted; the pilot-chosen E and targets are fixed after seeing a pilot of arm A only; three tunings per arm is a consistency guard, not a significance test; no test-set claim.

## 11. Decisions I need from the researcher (defaults in bold)
1. Network sizes and depth: **ResNet-20 family, 16-32-64, 3 blocks per stage** (alternative: ResNet-8, faster; or wider 32-64-128 from the start).
2. Optimiser: **AdamW as everywhere** (alternative: SGD with momentum, the usual ResNet choice, which changes the search space).
3. Kept fraction **0.3** for S30 and R30 (as in every setting) and Selective-Backprop beta **2 primary, 1 secondary**.
4. Margins and guards: **15%** (selective), **5%** (deep supervision), 10% (rows against number), accuracy margin 0.3 points, Ac tolerance 0.5 points, reach **80%**, intervals **99.2%**.
5. Seeds **20** for every group, three tunings of A and of B per network (the cost in section 9 is the price).
6. The all-trials-fail rule (highest late validation accuracy).
7. Augmentation (**crop + flip**) and **GroupNorm with 8 groups**.
8. Whether S30 and R30 should use the hyperparameters of **A1**, or of the A tuning with the lowest tuning score (the second is better for S30 and arguably fairer to it).

## 12. Approved changes (2026-12-29, D-049)

This section supersedes sections 4, 5, 9, 10 and 11 where they differ. The text above is kept as the draft.

The researcher approved five settings: (1) no deep-supervision arms; (2) both ResNet-20 networks with S30, R30, Selective-Backprop at beta 2 and 1, Ac on R-BN, 20 seeds, 15% margin; (3) a separately tuned top-30% arm; (4) test accuracy of the final runs, by a rule written in advance; (5) the model-size ladder later, as an exploratory study with its own plan.

### 12.1 Groups and runs
| group | arm | hyperparameters | seeds |
|---|---|---|---|
| A1, A2, A3 | baseline | three independent tunings | 3900 to 3919 |
| S30 | top 30% by loss, no warm-up | those of A1 | same |
| S30T | top 30% by loss, no warm-up | own tuning (one) | same |
| R30 | random 30% | those of A1 | same |
| SBT2, SBT1 | Selective-Backprop beta 2, beta 1 | own tunings (one each) | same |
| Ac (R-BN only) | approximate BatchNorm backward on all rows | those of A1 | same |

Final runs: 8 x 20 (R-GN) + 9 x 20 (R-BN) = **340**. Tunings per network: A x3, S30T, SB2, SB1 = 6 of 25 trials x 2 seeds, **600 tuning runs** in all. Total **940 runs**, about 31 to 47 GPU-hours at the draft's 2 to 3 minutes per run (the pilot replaces this estimate). S30T is tuned over arm A's search space (kept 0.3 and no warm-up fixed), with the same score and the same all-trials-fail rule. Tags t33 to t46 stay reserved; the plan file fixes the mapping at the lock.

### 12.2 Hypotheses
H18, H19, H20 and H22 as in section 5. H21 is withdrawn before the lock (its number is not reused). H23a / H23b (new): S30T against the pooled A, by the rule of H20. The error budget stays split over six comparisons (H18a/b, H20a/b, H23a/b): 99.2% intervals.

### 12.3 Test accuracy (descriptive; decides no hypothesis)
- The official 10,000 CIFAR-10 test images, normalised with the training statistics, no augmentation.
- Final runs only. The pilot and the tunings never load the test set.
- Evaluated once per run, with the weights after the last step of the horizon; no checkpoint is chosen. R-BN uses its running statistics.
- Read only after all final runs of both networks are done and the FLOPs verdicts are computed.
- Reported per group as the mean over seeds, with paired differences from A1 and from the pooled A (95% bootstrap intervals).
- No run is repeated and no configuration changed because of a test result.

### 12.4 Adopted from the draft defaults (check before the tag)
ResNet-20 (16-32-64, 3 blocks per stage), AdamW, batch 128, crop and flip, GroupNorm with 8 groups, kept 0.3, reach 80%, H19 margin 10%, Ac tolerance 0.5 points, A1's hyperparameters for S30 and R30, the all-trials-fail rule of section 3.

### 12.5 Open before the lock
H18 and H23 have a reach condition but no accuracy condition (H11 had one: final accuracy not more than 0.3 points below A). **[DECIDE]** whether to add it.

### 12.6 Before the tag
Build (tests first), pilot, then the lock commit with `configs/prereg_v7_plan.yaml`, `src/prereg7.py` and its tests (section 8). **No tag and no tuning run before that commit.**
