# Hypotheses

**Pre-registration status:** READY TO LOCK (finalized in D-019 on 2026-10-23; the lock is the git tag `prereg-v1` on the commit that contains this text, set **before** the Stage 3 main runs). Edits on 2026-10-21 (DR-002), 2026-10-22 (DR-004) and 2026-10-23 (DR-005) were made before the lock and are not post-hoc. After the tag, any change is labeled **post-hoc** and logged in `DRIFT_LOG.md`.

**Outcome rule for H1 and H6 (D-019, point 3):** per target in {0.97, 0.975} (0.98 reported, not decisive), the paired percentage change in mean FLOPs-to-target relative to arm A with a two-sided 97.5% paired-bootstrap interval [lo, hi] (10,000 resamples, bootstrap seed 0): **supported** if the point estimate is at most -15% and hi is below 0; **refuted** if lo is above -15% (the interval excludes a gain of 15% or more); **inconclusive** otherwise. Both primary targets must agree, and a gain must exceed the re-tuning shift of arm A (A2 vs A at the same target), or the verdict is inconclusive. Seeds 0 to 19 for A, D, B and A2; 0 to 9 for every other group. No seeds are added after the results are seen.

**Null result (applies to all):** no difference, or a loss, once the backward network's compute is counted.

---

## H1 (primary): the meeting loss makes training more efficient

- **Statement:** Adding the meeting loss reduces the steps and FLOPs needed to reach a target validation accuracy, compared with a tuned baseline at equal total compute.
- **Metrics:** FLOPs-to-target (decisive) and steps-to-target (reported) at targets 0.97 and 0.975 (0.98 secondary). A target is reached at the first of two consecutive evaluations at or above it (D-018). Arm D (tuned config `t1_meet_two`) against arm A (`t1_base_two`), seeds 0 to 19, 3,000 steps.
- **Pre-registered outcome (D-019, locked with `prereg-v1`):** *supported* if, at both 0.97 and 0.975, the paired change in mean FLOPs-to-target is at most -15% and its 97.5% bootstrap interval excludes zero, and the gain exceeds the A re-tuning shift; *refuted* if, at both targets, the 97.5% interval excludes a gain of 15% or more (lower bound above -15%); *inconclusive* otherwise (including when the two targets disagree). Note: arm D costs about 23% more FLOPs per step (F-003), so it needs about a 19% step reduction just to break even.
- **Expectation recorded before the runs:** a null or negative result is the likely outcome (F-006, F-008; R-20).
- **Status:** **refuted** (confirmatory, 2026-10-23: D needs +36.9% and +35.5% FLOPs at 0.97 and 0.975; status line edited after the lock, see DR-006)
- **Linked findings:** F-009 (result); F-006, F-008 (exploratory context)
- **Paper sections:** Introduction, 5.1

## H2 (specificity): the backward-derived target is what matters

- **Statement:** The gain is not matched by other auxiliary losses at the same layer: DSN-style deep supervision (arm B, primary implementation B-paper; B-code reported as a secondary implementation) and autoencoder reconstruction (arm C). Costs are compared at equal FLOPs, not equal cost per step.
- **Metrics:** same as H1, arms A to D.
- **Pre-registered threshold:** arm D beats both arm B and arm C under the same three-way rule as H1 (D relative to B and to C, 97.5% intervals, both primary targets). **Gated on H1:** tested only if H1 is supported (D-019); otherwise B and C are reported descriptively. Arm B is run on seeds 0 to 19, arm C on seeds 0 to 9 (so D versus C is paired on seeds 0 to 9). B's own comparison with A is H6.
- **Status:** not tested (H1 was not supported, so the gate of D-019 stays closed; descriptive results for B and C in E-008; status line edited after the lock, DR-006)
- **Linked findings:** none
- **Paper sections:** 5.2

## H3 (mechanism): the meeting gradient points the right way

- **Statement:** The gradient of the meeting loss on the lower layers is positively aligned with the true task gradient, and larger alignment goes with larger speedup.
- **Metrics:** cosine similarity between `g_task` and `g_meet` (see `docs/METHOD.md`); correlation of per-seed alignment with per-seed speedup.
- **Proposed success threshold:** median alignment positive at at least 90% of evaluation points after warm-up. Expectation from the literature: alignment is likely positive but well below 1 (Lee et al. 2015, Theorem 1 gives only a lower bound under perfect inverses; Meulemans et al. 2020 argue DTP follows Gauss-Newton-like targets).
- **Status:** supported on the pre-registered alignment threshold (2026-10-23: median alignment of arm D positive at 100% of evaluations after warm-up in 20 of 20 runs, about +0.75); the second half of the statement (larger alignment goes with larger speedup) is not supported: there is no speedup, and across 20 seeds the correlation is 0.15 (exploratory, p = 0.54). "After warm-up" was not defined numerically in advance; steps after 200 and after 1000 give the same result. Status line edited after the lock, DR-006
- **Linked findings:** F-009
- **Paper sections:** 6

## H4 (generality): the effect is not specific to one setting

- **Statement:** The effect holds on CIFAR-10, on a modular-arithmetic task, and with more than one optimizer.
- **Metrics:** same as H1 per setting.
- **Proposed success threshold:** supported on at least one setting beyond MNIST, and with both AdamW and SGD with momentum on at least one setting.
- **Status:** open
- **Linked findings:** none yet
- **Paper sections:** 5.3, 5.4

## H5 (confound control): the gain is not just a lower-layer learning-rate effect

- **Statement:** Arm D's gain over arm A is not reproduced by control E (arm A with a tuned lower-layer learning-rate multiplier `low_lr_mult`, tuned with the same trial budget). Control F (exact-gradient target) is reported as a reference.
- **Metrics:** same as H1.
- **Pre-registered threshold:** arm D beats arm E under the H1 three-way rule (97.5% intervals, both primary targets). **Gated on H1** (D-019). If H1 is supported, the E refinement runs first: `low_lr_mult` in {0.5, 1, 2, 4, 8} swept on arm A's tuned config (`t1_base_two.yaml`) with fresh selection seeds (at least 100), the D-017 score and the D-018 rule, and the winner is run on the same seeds as D. Arm E as tuned in the t1 sweep (seeds 0 to 9) is reported either way.
- **Status:** not tested (H1 was not supported; the E refinement was not run; arm E as tuned is reported descriptively in E-008; status line edited after the lock, DR-006)
- **Linked findings:** none
- **Paper sections:** 5.2, 6
- **Note on control F (corrected 2026-10-22, D-018):** control F is nearly inert as implemented (F-005): its gradient on the middle state is about 0.0016 times `lam_meet` times the task gradient, so it is pre-registered as a **negative control** (arm A plus 5.8% FLOPs per step). No inference is drawn from F under AdamW. Its rescaling is decided at Stage 5, before the SGD experiments (R-19).

## H6 (generated from F-007): deep supervision is more efficient than the tuned baseline

- **Origin:** *generated from an exploratory finding* (F-007: at the selection level arm B-paper scores 191.2 GFLOPs to 0.975 against 232.6 for both tunings of arm A, 18% lower; its runner-up is 6% lower). It is added to the pre-registration on 2026-10-23, before any final seed, so the test is confirmatory; the origin is stated wherever the result is reported.
- **Statement:** Deep supervision on the middle state (arm B, B-paper implementation, tuned config `t1_deepsup_two`) reduces the FLOPs needed to reach a target validation accuracy compared with the tuned baseline at equal compute.
- **Metrics and rule:** exactly as H1 (targets 0.97 and 0.975, 97.5% paired-bootstrap interval, margin 15%, both targets must agree, gain must exceed the A re-tuning shift), arm B against arm A, seeds 0 to 19.
- **Status:** **refuted** (confirmatory, 2026-10-23: B is +2.3% and +1.7% against A at 0.97 and 0.975; status line edited after the lock, see DR-006; against the second tuning of A the sign differs, F-011)
- **Linked findings:** F-010 (result), F-011; F-006, F-007 (exploratory context)
- **Paper sections:** 5.2

## H7a (generated from F-012, F-016 to F-018): the selective backward pass, bolted onto the tuned baseline, reduces the FLOPs needed to reach a target validation accuracy

- **Origin:** *generated from exploratory findings* (F-012: arm S needed 0.61 to 0.63 of A's FLOPs to 0.97 and 0.975 in the pilot, E-010; F-017 and F-018 add two further seed groups, E-017 and E-018, at 22% to 38% fewer FLOPs than A1). It is added to the pre-registration on 2026-10-27, before any seed of the `prereg-v2` plan (1300 to 1319) has been run, so the test is confirmatory; the origin is stated wherever the result is reported. The margin of 15% is the one fixed in D-019 and D-023 and was not changed after any look at S (D-023).
- **Statement:** In the MNIST MLP setting of D-008, arm S (selective backward pass: full-batch forward, backward only through the 30% of rows with the highest loss, `sel_frac` 0.3, `sel_mode` top, `sel_warmup` 100, `configs/prereg_v2/S30.yaml`) with the hyperparameters of the tuned baseline A1 (`configs/tuned/t1_base_two.yaml`) needs fewer FLOPs than A1 to reach a target validation accuracy at equal total compute.
- **Metrics and rule:** FLOPs-to-target (decisive) and steps-to-target (reported) at targets 0.97 and 0.975; a target is reached at the first of two consecutive evaluations at or above it (D-018); FLOPs counted by `src/flops.py` (full-batch forward plus the backward pass of the rows kept; the selection itself and the optimizer are not counted); S30 against A1 on 20 paired seeds (1300 to 1319), 3,000 steps. Outcome as H1 (D-019): *supported* if, at both targets, the paired change in mean FLOPs-to-target is at most -15% and its 97.5% paired-bootstrap interval (alpha 0.025, 10,000 resamples, seed 0, `scripts/analyze_prereg2.py`) excludes zero, **and** the gain exceeds the re-tuning shift of A; *refuted* if, at both targets, the interval excludes a gain of 15% or more (lower bound above -15%); *inconclusive* otherwise, including when the two targets disagree.
- **Re-tuning shift (rule `max_gain`, fixed in `configs/prereg_v2_plan.yaml` and decided in `docs/notes/prereg-v2-plan.md` on 2026-10-27):** at each target the shift is the largest reduction in mean FLOPs-to-target, against A1 on the same 20 seeds, achieved by any of A2 (`t2`), A5, A6, A7 and A8 (tunings `t5` to `t8`), taken from their paired percentage changes (0 if none is below A1). The gain of S (the size of its paired change against A1) must be larger than the shift for a *supported* verdict, otherwise the outcome is inconclusive. The shift is a maximum over five noisy point estimates, so it is biased upward, which makes *supported* harder, not easier. The rules `max_abs` and `median_abs` are printed as descriptive. The rule was chosen by the assistant at the researcher's delegation, knowing that A2 alone changed A1's FLOPs by +34.0% (0.97) and +17.2% (0.975) on the Stage 3 seeds (F-011).
- **Expectation recorded before the runs:** a supported verdict is plausible because S's saving against A1 was 22% to 38% on three seed groups; an inconclusive verdict through the shift is a real possibility, because the four further tunings of A scored 8% to 15% below A1 in-sample (E-019) and selection scores did not predict final-seed rankings before (F-011, R-21). No stronger prediction is made.
- **Status:** **supported** (confirmatory, 2026-10-27: S30 against A1 is -35.1% [-38.6, -31.5] at 0.97 and -38.4% [-41.2, -35.6] at 0.975, the gain exceeds the re-tuning shift of 5.5% and 3.9%; status line edited after the lock, see DR-013)
- **Linked findings:** F-019 (result), E-022 (final runs); F-012, F-016, F-017, F-018 (exploratory context); E-019 to E-021 (selection runs)
- **Paper sections:** to be assigned

## H7b (generated from F-017): the saving of the selective backward pass is not only a batch-size effect

- **Origin:** *generated from an exploratory finding* (F-017: against the best small batch with a lighter tuning, S30 was 12% (0.97) and 29% (0.975) below on 3 seeds, one seed at parity). Added on 2026-10-27, before any `prereg-v2` seed, so the test is confirmatory.
- **Statement:** On the same 20 seeds, arm S as in H7a needs fewer FLOPs to reach the targets than the fully tuned small-batch arm B48: arm A at batch size 48, tuned with the full 25-trial search of A (tag `t9`, `configs/tuned/t9_base_b48_two.yaml`), run for 8,000 steps (the same number of samples as 3,000 steps at batch 128) with evaluations every 125 steps.
- **Metrics and rule:** as H7a (targets 0.97 and 0.975, two-consecutive crossing, paired 97.5% interval) but with a margin of **0%** and no re-tuning shift: *supported* if, at both targets, the paired change is at most 0 and the interval's upper end is below 0; *refuted* if, at both targets, the interval's lower end is above 0; *inconclusive* otherwise. H7b rules out a batch-size explanation; it is not a second 15% target.
- **Limits stated in advance:** one batch size (48, the best in E-017) is tuned and none other is searched; B48 was tuned in its own tag with two selection seeds while S inherits A1's hyperparameters (conservative for S); the evaluation spacing of B48 (125 steps = 6,000 samples) is finer than A's (6,400 samples), which can move its crossing by at most one interval in B48's favour.
- **Status:** **supported** (confirmatory, 2026-10-27: S30 against the tuned batch-48 arm is -30.2% [-35.7, -24.3] at 0.97 and -35.5% [-39.8, -30.9] at 0.975; status line edited after the lock, see DR-013)
- **Linked findings:** F-019 (result), E-022 (final runs); F-017 (exploratory context); E-020 (selection runs)
- **Paper sections:** to be assigned

## Roles of the groups of `prereg-v2` (D-023, `configs/prereg_v2_plan.yaml`)

Seeds 1300 to 1319 in every group (paired), 3,000 steps except B48 (8,000). A1 (`t1_base_two`): reference of H7a. S30: decides H7a and H7b. B48: reference of H7b. A2, A5 to A8 (tunings `t2`, `t5` to `t8` of arm A): supply the re-tuning shift and the noise-floor outcome (LARGE, SMALL or MIXED, as in D-022); reported, they decide nothing else. S20 (`sel_frac` 0.2), S30T (S tuned once, tag `t10`, E-021) and the random control R30 are descriptive and never decide a claim. Wall-clock time per step and a derived time-to-target at one and eight threads are a reported secondary (E-016); FLOPs stay primary and the paper says that time saves less. A second setting (Fashion-MNIST MLP) is outside this lock.

## Roles of the other groups (D-019)

Reported with means, intervals and paired differences, never used to decide a claim: A2 (second tuning of arm A; supplies the re-tuning shift), B-code (`deepsup_code`), C (when H2 is gated in), E, F (negative control), and the variants V1 (`meet_noise`), V2 (`meet_ao`), V3 (`meet_frozen`). H3 (alignment) is a mechanism check using the logged `align` of the arm D, V1, V2 and F runs. H4 is outside Stage 3.


## H8 (generated from F-022, F-023, F-024): selecting the rows from the first update, with 20% of the rows kept, reduces the FLOPs needed to reach a target validation accuracy below the tuned baseline's

- **Origin:** *generated from exploratory findings* (E-024 and E-025, two groups of 10 paired seeds, 2100 to 2109 and 2110 to 2119: S20 without warm-up was the cheapest of 14 arms in the first, replicated in the second against S20, and pooled over the 20 seeds it needed 48.7% (0.97) and 50.9% (0.975) fewer FLOPs than A1). Added on 2026-10-30, before any seed of the `prereg-v3` plan (2300 to 2319) has been run, so the test is confirmatory; the origin is stated wherever the result is reported. The margin of 15% is the one of D-019 and H7a and was not set after looking at S20w0 (D-026).
- **Statement:** In the MNIST MLP setting of D-008, arm S20w0 (selective backward pass: full-batch forward, backward only through the 20% of rows with the highest loss, `sel_frac` 0.2, `sel_mode` top, `sel_warmup` 0, i.e. selection from the first update; `configs/prereg_v3/S20w0.yaml`) with the hyperparameters of the tuned baseline A1 (`configs/tuned/t1_base_two.yaml`) needs fewer FLOPs than A1 to reach a target validation accuracy at equal total compute.
- **Metrics and rule:** as H7a (D-019): FLOPs-to-target (decisive) and steps-to-target (reported) at 0.97 and 0.975, a target reached at the first of two consecutive evaluations at or above it (D-018), FLOPs as counted by `src/flops.py`, 20 paired seeds (2300 to 2319), 3,000 steps. *Supported* if, at both targets, the paired change in mean FLOPs-to-target is at most -15% and its paired-bootstrap interval excludes zero **and** the gain exceeds the re-tuning shift of A; *refuted* if, at both targets, the interval excludes a gain of 15% or more (lower bound above -15%); *inconclusive* otherwise, including when the two targets disagree. **Interval:** three confirmatory comparisons (H8, H9, H10) share the error budget of 0.05, as D-019 did for two, so each interval has alpha = 0.05 / 3 (a 98.33% percentile interval, 10,000 resamples, seed 0; `src/prereg3.py`, `scripts/analyze_prereg3.py`).
- **Re-tuning shift (rule `max_gain`, as H7a; `configs/prereg_v3_plan.yaml`):** at each target the largest reduction in mean FLOPs-to-target against A1 on these 20 seeds achieved by any of A2 (`t2`), A5, A6, A7, A8 (`t5` to `t8`), taken from their paired changes (0 if none is below A1); the gain of S20w0 must exceed it. The five tunings are re-run on the new seeds; shifts measured on other seeds are not comparable (F-011). The shift applies to H8 only: S30 and the tuned Selective-Backprop are fixed references, not re-tunings of A.
- **Expectation recorded before the runs:** a supported verdict is expected, with a gain near 49% to 51% (pooled over the exploratory seeds; against A1 the two looks agreed, -50.3% / -50.8% and -47.1% / -51.0%, while the gain against S20 shrank by about a fifth between them); the shift in `prereg-v2` was 5.5% and 3.9%, and a shift near the gain is not expected. About half of the saving against S20 is arithmetic (the 100 full steps of the warm-up cost 6.87 GFLOPs more than 100 selective steps, E-025), which is a real FLOP saving and counts here.
- **Status:** supported (E-027: -48.5% [-52.1, -44.2] at 0.97 and -48.8% [-53.4, -43.8] at 0.975, shift 2.1% and 4.0%, 20 of 20 seeds; F-025; DR-018)
- **Linked findings:** F-021 to F-024 (exploratory context); E-024, E-025, E-026; F-025 and E-027 (confirmatory result), F-026
- **Paper sections:** to be assigned

## H9 (generated from F-022, F-023): S20w0 saves FLOPs also against the arm confirmed in `prereg-v2`

- **Origin:** *generated from exploratory findings* (pooled over 20 seeds, S20w0 against S30: -22.6% / -21.9%, intervals ending at -18.4% / -14.3%). Added on 2026-10-30, before any `prereg-v3` seed.
- **Statement:** On the same 20 seeds, S20w0 needs fewer FLOPs than S30 (`sel_frac` 0.3, `sel_mode` top, `sel_warmup` 100, A1's hyperparameters, `configs/prereg_v3/S30.yaml`: the arm of H7a).
- **Metrics and rule:** as H8 with a margin of **10%** and **no re-tuning shift**. *Supported* if, at both targets, the paired change is at most -10% and the interval excludes zero; *refuted* if, at both targets, the interval's lower bound is above -10%; *inconclusive* otherwise.
- **Limits stated in advance:** S20w0 differs from S30 in two settings at once (kept fraction 0.2 against 0.3, and no warm-up against 100 steps); H9 tests the combination and does not say which part produces the saving. The groups S20 (0.2 with warm-up 100) and S20w10 split it descriptively, and the report gives the FLOPs with the warm-up steps charged like selective steps (secondary). The sizes of the two parts in the exploratory looks were about 8% to 10% (fraction, against S30) and 13% to 16% (warm-up, against S20), of which about 6.87 GFLOPs of the second is the saved cost of full steps.
- **Status:** supported (E-027: -22.2% [-29.1, -14.7] at 0.97 and -19.1% [-26.1, -11.7] at 0.975, 19 and 18 of 20 seeds; F-025; DR-018)
- **Linked findings:** F-020, F-022, F-023, F-024 (exploratory context); F-019 (S30 against A1, confirmatory); F-025 and E-027 (confirmatory result), F-026
- **Paper sections:** to be assigned

## H10 (generated from F-021, E-026): S20w0 saves FLOPs also against Selective-Backprop tuned in the baseline's own protocol

- **Origin:** *generated from exploratory findings* (E-024: Selective-Backprop as released with A1's hyperparameters needed 44% / 84% more FLOPs than S30; F-021). The tuned configuration is the winner of tag `t11` (E-026, selection runs on seeds 9200 and 9201, in-sample 209.9 GFLOPs to 0.975). Added on 2026-10-30, before any `prereg-v3` seed.
- **Statement:** On the same 20 seeds, S20w0 needs fewer FLOPs than the arm SBT: Selective-Backprop as released (`sb_beta` 2.0, history 1,024, one-epoch priming; arm `sb`, `src/sb.py`) with the hyperparameters of tag `t11` (`configs/tuned/t11_sb_two.yaml`: `lr`, `wd`, `act`, `lr_schedule` tuned with the 25-trial protocol of arm A).
- **Metrics and rule:** as H8 with a margin of **15%** and **no re-tuning shift**, on the **uncached** FLOP count (every selection forward pass and the second forward pass charged: the released algorithm, D-025); steps (updates) and the cached count (only the backward part of an update charged) are reported next to it and decide nothing.
- **Limits stated in advance:** FLOPs only, not wall-clock time: the published gains of Selective-Backprop are wall-clock gains on deeper image models, and this MLP is small, so H10 says nothing about a GPU or an image network. SBT was tuned in its own tag on two selection seeds, while S20w0 inherits A1's hyperparameters (conservative for S20w0); beta, the history length and the priming length were not searched. The top-k rule of S is not new (Ordered SGD, online hard example mining, `docs/LITERATURE.md`); H10 is a controlled FLOP comparison, not a claim of a new method.
- **Expectation recorded before the runs:** a supported verdict is expected: if SBT costs on the final seeds about what it did at selection (209.9 GFLOPs uncached to 0.975, 182.7 cached) and S20w0 about 108, S20w0 would be about 48% below it on the uncached count and about 41% below on the cached count; in-sample scores flatter SBT, so the gap is more likely to be larger than smaller.
- **Status:** supported (E-027: -46.5% [-52.3, -40.3] at 0.97 and -53.6% [-58.3, -48.2] at 0.975 on the uncached count, 20 of 20 seeds; cached -40.5% and -46.1%; F-025; DR-018)
- **Linked findings:** F-021 (exploratory context); E-024, E-026; F-025 and E-027 (confirmatory result), F-026
- **Paper sections:** to be assigned

## Roles of the groups of `prereg-v3` (D-026, `configs/prereg_v3_plan.yaml`)

Seeds 2300 to 2319 in every group (paired), 3,000 steps, 13 groups, 260 runs. A1 (`t1_base_two`): reference of H8. S20w0: decides H8, H9 and H10. S30: reference of H9. SBT (tag `t11`): reference of H10. A2, A5 to A8 (tunings `t2`, `t5` to `t8` of arm A): supply the re-tuning shift of H8 and the noise-floor outcome (LARGE, SMALL or MIXED, D-022); reported, they decide nothing else. S20 (`sel_frac` 0.2, warm-up 100), S15 (`sel_frac` 0.15, warm-up 100), S20w10 (`sel_frac` 0.2, warm-up 10) and the random control R20w0 (20% of the rows at random, no warm-up) are descriptive and never decide a claim. Secondary, reported: the cached count of SBT against S20w0; S20w0 against S20 and S20w10 in FLOPs and steps; the FLOPs of S20 with its warm-up steps charged like selective steps; the number of seeds in which S20w0 is cheaper than each reference. Wall-clock time per step and a derived time to target at one and eight threads are a reported secondary measured separately (the timing script is not part of this lock); FLOPs stay primary and the paper says that time saves less (F-016). A second setting (Fashion-MNIST MLP) is outside this lock.

## H11 (generated from F-033, F-035): on Fashion-MNIST the selective backward pass with 30% of the rows kept and no warm-up reduces the FLOPs needed to reach a target validation accuracy below the tuned baseline's, without a loss of accuracy

- **Origin:** *generated from exploratory findings* (E-039, F-035: in setting study 2, on seeds 2500 to 2509, S30 reached both targets in 10 of 10 seeds with -33.4% and -38.4% FLOPs against A at A's accuracy; the fraction 0.3 was chosen after S20 had failed in setting study 1, E-037, F-033, so the exploratory result is a selected one). Added on 2026-11-29, before any seed of the `prereg-v4` plan (2700 to 2719) has been run, so the test is confirmatory; the origin is stated wherever the result is reported. The margin of 15% is the one of D-019 and was not set after looking at S30 (D-034).
- **Statement:** In the Fashion-MNIST setting of D-031 (784-256-128-256-10 MLP, AdamW, 3,000 steps), arm S30 (selective backward pass: full-batch forward, backward only through the 30% of rows with the highest loss, `sel_frac` 0.3, `sel_mode` top, `sel_warmup` 0; `configs/prereg_v4/S30.yaml`) with the hyperparameters of the baseline A tuned on Fashion-MNIST (`configs/tuned/t17_f_base_two.yaml`) needs fewer FLOPs than A to reach a target validation accuracy, and is not less accurate.
- **Metrics and rule:** FLOPs-to-target (decisive) and steps-to-target (reported) at **0.885 and 0.89** (the targets of the Fashion-MNIST probe, E-036), a target reached at the first of two consecutive evaluations at or above it (D-018), a target not reached charged the whole run, FLOPs as counted by `src/flops.py`, 20 paired seeds (2700 to 2719). *Supported* if (a) at both targets the paired change in mean FLOPs-to-target is at most -15% and its paired-bootstrap interval excludes zero **and** the gain exceeds the re-tuning shift of A; (b) S30 reaches **both targets in at least 16 of the 20 seeds**; (c) the final accuracy (mean of the last 5 evaluations) of S30 minus A's has a paired-bootstrap interval whose lower end is above **-0.3 points**. *Refuted* if, at both targets, the interval excludes a gain of 15% or more (lower bound above -15%). *Inconclusive* otherwise, including when the targets disagree and when (a) holds but (b) or (c) fails (a gain bought with seeds that miss the targets, or with accuracy, is not the claim). **Interval:** three confirmatory comparisons (H11, H12, H13) share an error budget of 0.05: 98.33% intervals (alpha 0.05 / 3), as in `prereg-v3`.
- **Re-tuning shift (rule `max_gain`; `configs/prereg_v4_plan.yaml`):** at each target the largest reduction in mean FLOPs-to-target against A on these 20 seeds achieved by A2 (the second tuning of A on Fashion-MNIST, tag `t18`), from its paired change (0 if it is not below A); the gain of S30 must exceed it. The re-tuning is re-run on the new seeds. In setting study 1 the shift was 1.7% and 2.1%.
- **Expectation recorded before the runs:** a supported verdict is expected, with a gain of 25% to 40% (the exploratory estimate, -33% and -38%, comes from a selected fraction and is likely optimistic); reach in about 20 of 20 seeds; final accuracy within +-0.3 points of A (exploratory: +0.11 points, interval -0.02 to +0.24). A gain below 15%, or a failure of the accuracy condition, would mean that the f2 estimate was an artifact of the selection of the fraction.
- **Limits stated in advance:** Fashion-MNIST and this MLP only; the fraction 0.3 was chosen after seeing 0.2 fail; FLOPs, not wall-clock time; A's hyperparameters are used for S30 (tuning S30 itself gave a little more at 0.5 in f2: TS50, not tested here).
- **Status:** supported (E-040, F-036: -32.2% and -37.3% against A, 20 of 20 seeds reach both targets, accuracy -0.0 points)
- **Linked findings:** F-033, F-035 (exploratory context); E-036 to E-039
- **Paper sections:** to be assigned

## H12 (generated from F-035): on Fashion-MNIST S30 saves FLOPs also against the tuned shallow network

- **Origin:** *generated from exploratory findings* (E-039: S30 against the tuned one-hidden-layer network S, -2.9% [-10, +6] at 0.885 and -10.1% [-15, -6] at 0.89 on seeds 2500 to 2509, not a pre-registered comparison). Added on 2026-11-29, before any `prereg-v4` seed has been run.
- **Statement:** On the same 20 seeds, S30 needs fewer FLOPs than the arm S: the shallow network (arm `shallow` of the meeting-network study, the forward chain of the equal-cost node with a linear head; `configs/tuned/t17_f_shallow_two.yaml`) tuned with the 25-trial protocol on Fashion-MNIST.
- **Metrics and rule:** as H11 (a) and (b), with a margin of **10%** and **no re-tuning shift**; no accuracy condition. A comparison with the cheapest known alternative, not with the baseline; a margin of 10% was chosen because the exploratory estimate lies near it.
- **Expectation recorded before the runs:** inconclusive or refuted at 0.885 (the exploratory gain there was -2.9%), a possible gain near 10% at 0.89: an unsupported verdict is the expected one.
- **Limits stated in advance:** S is tuned on two selection seeds like every arm and is tuned for this dataset; S30 inherits A's hyperparameters (conservative for S30).
- **Status:** refuted (E-040, F-036: -3.6% and -6.1% against the shallow network; the intervals exclude a 10% gain)
- **Linked findings:** F-032, F-033, F-035; E-035, E-039
- **Paper sections:** to be assigned

## H13 (generated from F-035, F-021): on Fashion-MNIST S30 saves FLOPs also against Selective-Backprop tuned on the dataset

- **Origin:** *generated from exploratory findings* (E-039: S30 against SBT, -50.2% and -52.9% on seeds 2500 to 2509; on MNIST H10 was supported, E-027). Added on 2026-11-29, before any `prereg-v4` seed has been run.
- **Statement:** On the same 20 seeds, S30 needs fewer FLOPs than the arm SBT: Selective-Backprop as released (`sb_beta` 2.0, history 1,024, one-epoch priming; arm `sb`, `src/sb.py`) with the hyperparameters of tag `t17` on Fashion-MNIST (`configs/tuned/t17_f_sb_two.yaml`).
- **Metrics and rule:** as H11 (a) and (b) with a margin of **15%**, **no re-tuning shift**, on the **uncached** FLOP count (every selection forward pass and the second forward pass charged, D-025); steps and the cached count are reported next to it and decide nothing.
- **Expectation recorded before the runs:** a supported verdict, with a gain near 50% on the uncached count.
- **Limits stated in advance:** FLOPs only, not wall-clock time; SBT keeps the highest accuracy in f1 and f2 (0.9015 against S30's 0.8968): H13 says nothing about accuracy.
- **Status:** supported (E-040, F-036: -48.4% and -52.1% against Selective-Backprop, uncached)
- **Linked findings:** F-021, F-025, F-035 (context); E-026, E-027, E-037, E-039
- **Paper sections:** to be assigned

## Roles of the groups of `prereg-v4` (D-034, `configs/prereg_v4_plan.yaml`)

Seeds 2700 to 2719 in every group (paired), 3,000 steps, 7 groups, 140 runs. A (`t17_f_base_two`): reference of H11. S30: decides H11, H12 and H13. S (`t17_f_shallow_two`): reference of H12. SBT (`t17_f_sb_two`): reference of H13. A2 (`t18_f_base_two`): supplies the re-tuning shift of H11 and the noise floor; reported, it decides nothing else. S50 (`sel_frac` 0.5) and S20 (`sel_frac` 0.2, a replication of the plateau of F-033), both without warm-up and with A's hyperparameters: descriptive, they decide nothing.

## H14 (generated from F-038, E-044): on CIFAR-10 flattened pixels deep supervision reduces the FLOPs needed to reach a target validation accuracy below the better-tuned baseline's, without a loss of accuracy

- **Origin:** *generated from an exploratory finding* (E-044, F-038: in setting study 3, on seeds 2900 to 2909, B needed -19.6% / -24.9% FLOPs against the first tuning A at +1.18 accuracy points, and about -11.5% / -12.7% against the second tuning A2 by the ratio of means). B is the only one of the four method families that worked on CIFAR-10; it was picked out of eleven groups, and its tuning (t22) was not repeated, so the exploratory estimate is a selected one. H6 (MNIST, prereg-v1) was refuted: deep supervision is not generally better. Added on 2026-12-04, before any seed of the `prereg-v5` plan has been run, so the test is confirmatory; the origin is stated wherever the result is reported. The reference is A2, the better of the two existing tunings of A, as the researcher asked ("A2-level tuning as the reference"); that choice is conservative for B (D-038).
- **Statement:** In the setting of D-035 (3072-256-128-256-10 MLP on flattened, normalised CIFAR-10, AdamW, 3,000 steps), arm B (deep supervision on the middle state; tuned config `configs/tuned/t22_g_deepsup_two.yaml`) needs fewer FLOPs than arm A at its second tuning (`configs/tuned/t23_g_base_two.yaml`) to reach a target validation accuracy, and is not less accurate.
- **Metrics and rule:** FLOPs-to-target (decisive) and steps-to-target (reported) at **0.53 and 0.535** (the targets of the CIFAR-10 probe, E-043), a target reached at the first of two consecutive evaluations at or above it (D-018), a target not reached charged the whole run, FLOPs as counted by `src/flops.py`, 20 paired seeds (3300 to 3319). *Supported* if (a) at both targets the paired change in mean FLOPs-to-target is at most **-5%** and its paired-bootstrap interval excludes zero (no re-tuning shift); (b) B reaches **both targets in at least 16 of the 20 seeds**; (c) the final accuracy (mean of the last 5 evaluations) of B minus A2's has a paired-bootstrap interval whose lower end is above **-0.3 points**. *Refuted* if, at both targets, the interval excludes a gain of 5% or more (lower bound above -5%). *Inconclusive* otherwise, including when the targets disagree and when (a) holds but (b) or (c) fails. **Interval:** two confirmatory comparisons (H14, H15) share an error budget of 0.05: 97.5% intervals (alpha 0.05 / 2).
- **Margin:** 5% is the smallest gain that would be worth reporting for a method that adds an auxiliary head and a tuned loss weight; it was fixed before the power check, not tuned to the data. A bootstrap power check on the 10 exploratory seeds (resampling to 20 seeds, true effect taken as the observed one) gives P(supported) above 0.98 for H14; the check is in `docs/notes/prereg-v5.md`.
- **No re-tuning shift:** the reference is already the better of two independent tunings of A, and no third tuning is part of this plan. The first tuning A (`t22_g_base_two.yaml`) is a descriptive group. A reader should note what is **not** controlled: B has had one tuning, A two.
- **Expectation recorded before the runs:** supported, with a gain of 8% to 13% against A2 (the exploratory estimate, -11.5% / -12.7%, is selected and likely optimistic); reach 20 of 20 seeds; accuracy at least as high as A2's (exploratory against A: +1.18 points). A gain below 5%, or a loss of accuracy, would mean that the g1 estimate was selection noise.
- **Limits stated in advance:** this MLP on flattened CIFAR-10 only (a small, weak network: it reaches 54% accuracy); FLOPs, not wall-clock time; one tuning of B; the targets are low accuracies of a weak model, not a state of the art.
- **Status:** **supported** (2026-12-04, E-048, F-041): B against A2 -8.3% [-13.5, -3.1] at 0.53 and -10.9% [-14.5, -7.0] at 0.535, 20 of 20 seeds reach both targets, accuracy +1.0 points [+0.7, +1.3]; the expectation (8% to 13%) was met
- **Linked findings:** F-041 (confirmatory); F-038 (exploratory context); E-048; E-043, E-044
- **Paper sections:** to be assigned

## H15 (generated from F-040, E-047): with the small CIFAR-10 CNN deep supervision reduces the FLOPs needed to reach a target validation accuracy below the better-tuned baseline's, without a loss of accuracy

- **Origin:** *generated from an exploratory finding* (E-047, F-040: in setting study 4, on seeds 3200 to 3209, B needed -21.4% / -26.2% FLOPs against the first tuning A but only -5.6% [-15.5, +4.6] / -7.6% [-16.8, +1.0] against A2, with accuracy +0.66 points [-0.33, +1.65]; the first tuning of A on the CNN was weak, the re-tuning shift was 16.8% / 20.1%). Added on 2026-12-04, before any seed of the `prereg-v5` plan has been run, so the test is confirmatory.
- **Statement:** In the setting of D-037 (small plain CNN, 8-16-32 channels, 0.30 M parameters, CIFAR-10, AdamW, 3,000 steps), arm B (tuned config `configs/tuned/t24_c_deepsup_two.yaml`) needs fewer FLOPs than arm A at its second tuning (`configs/tuned/t25_c_base_two.yaml`) to reach a target validation accuracy, and is not less accurate.
- **Metrics and rule:** as H14 (a), (b) and (c), at **0.63 and 0.635** (the targets of the `cifar10cnn` probe), 20 paired seeds (**3400 to 3419**), margin **5%**, no re-tuning shift, 97.5% intervals.
- **Expectation recorded before the runs, and power:** **inconclusive is the most likely outcome.** The exploratory gain (-5.6% / -7.6%) is close to the margin and its interval included zero; the bootstrap power check gives P(supported) of about 0.22 at 20 seeds (about 0.47 at 40), and the true gain is probably smaller than the exploratory one (selected). The comparison is pre-registered anyway because the CNN is the setting where the better-tuned reference removed most of B's gain, and a precise estimate (a refutation of gains above 5%, or a supported small gain) is itself the result.
- **Limits stated in advance:** this small CNN on CIFAR-10 only (66% accuracy, no pooling or normalisation); one tuning of B, two of A, and the tuning of A2 (t25) was run after seeing that t24 was weak.
- **Status:** **inconclusive** (2026-12-04, E-048, F-041): -9.1% [-17.5, -0.5] at 0.63 (supported there) and -9.0% [-19.8, +1.9] at 0.635 (the interval includes zero), accuracy +0.5 points [+0.1, +0.9], 20 of 20 seeds reach both targets; both targets must agree, so the verdict is inconclusive, as expected (power about 0.22)
- **Linked findings:** F-041 (confirmatory); F-040 (exploratory context); E-048; E-046, E-047
- **Paper sections:** to be assigned

## Roles of the groups of `prereg-v5` (D-038, `configs/prereg_v5_plan.yaml`)

Seeds 3300 to 3319 (setting G, CIFAR-10 pixels, MLP) and 3400 to 3419 (setting C, small CNN), paired within a setting, 3,000 steps, 6 groups, 120 runs. G_A2 (`t23_g_base_two`) and C_A2 (`t25_c_base_two`): references of H14 and H15. G_B (`t22_g_deepsup_two`) and C_B (`t24_c_deepsup_two`): decide H14 and H15. G_A (`t22_g_base_two`) and C_A (`t24_c_base_two`), the first tuning of A: descriptive, they decide nothing (they give the comparison with the first tuning and the noise floor between two tunings). The two settings are analysed separately; there is no pooled verdict.

## H16 (generated from F-041): on CIFAR-10 flattened pixels deep supervision needs fewer FLOPs than the baseline across independent tunings of both, not only at the one tuning of each that was compared in H14

- **Origin:** *generated from a confirmatory finding with a stated limit* (E-048, F-041: H14 supported, B -8.3% / -10.9% against A2, but B had one tuning and A two, and the two tunings of A differ by 11% to 13%, about the size of the gain). Added on 2026-12-04, before any of the six new tunings was run and before any seed of this plan was run, so the test is confirmatory; the origin is stated wherever the result is reported.
- **Statement:** In the setting of D-035 (3072-256-128-256-10 MLP on flattened, normalised CIFAR-10, AdamW, 3,000 steps), arm B (deep supervision on the middle state) needs fewer FLOPs than arm A to reach a target validation accuracy when each arm is tuned three times independently (25 trials x 2 selection seeds each, own trials and own selection seeds), all six tunings are run on the same 20 fresh paired seeds, and the arms are compared over their tunings.
- **Groups (fixed by name in `src/prereg6.py` and `configs/prereg_v6_plan.yaml`):** A tunings G_A1 (t22), G_A2 (t23), G_A3 (t28, new); B tunings G_B1 (t22), G_B2 (t26, new), G_B3 (t27, new); seeds 3500 to 3519.
- **Metrics and rule:** FLOPs-to-target at **0.53 and 0.535** (D-018 crossing rule; a miss charged the whole run; FLOPs as counted by `src/flops.py`). **Supported** if all of (a) to (d) hold; **refuted** if (a) is refuted at both targets; **inconclusive** otherwise. (a) *Pooled gain:* per seed the mean over an arm's three tunings; the paired percentage change of B against A over the 20 seeds has, at both targets, a point value at most **-5%** and a 97.5% paired-bootstrap interval that excludes zero (two comparisons, H16 and H17, share an error budget of 0.05; no re-tuning shift; refuted: the interval excludes a gain of 5% or more). (b) *Tuning level* (guards against the luck of a tuning): at both targets the median of B's three tuning means is at least **5%** below the median of A's three, and in at least **7 of the 9** pairs (B tuning, A tuning) the B tuning's mean is lower. (c) *Reach:* at least 80% of B's 60 runs reach both targets. (d) *Accuracy:* the final accuracy (mean of the last 5 evaluations, averaged over the three tunings of an arm per seed) of B minus A has a paired interval whose lower end is above **-0.3 points**.
- **Why this rule, and what it cannot do:** with three tunings per arm no rank test can reach a p below 0.05 (the exact one-sided p of the most favourable ordering is 1 / 20), so (b) is a consistency guard, not a significance test; (a) carries only the seed noise and treats the six tunings as given. Reported, never decisive: the exact permutation p of the pair count, a hierarchical bootstrap that also resamples the tunings, the 3 x 3 matrix of the nine pairs, the spread of the tunings within each arm, and the replication of H14's comparison (G_B1 against G_A2) on these seeds. A simulation (tuning draws log-normal with a standard deviation of 7% to 10%, a true gain of 9% to 12%) gives a probability of about 0.5 to 0.8 that (a) and (b) both hold at one target; the margin and the 7-of-9 threshold were fixed before the tunings, not tuned to data.
- **Expectation recorded before the runs:** supported is the more likely outcome (the first two tunings of A are 11% to 13% apart, B's first tuning is 8% to 11% below the better of them; the pooled gain should be about 10% to 15% because A1 is the weaker tuning), but not certain (probability about 0.5 to 0.6): one unlucky B tuning would fail (b) while (a) still holds. Either result is informative: if (b) fails with (a) holding, the gain of H14 was partly the luck of B's tuning.
- **Limits stated in advance:** this MLP on flattened CIFAR-10 only; three tunings per arm is the smallest number that gives a rank statistic at all; FLOPs, not wall-clock; tuning noise is estimated from three draws.
- **Status:** **supported** (2026-12-06, E-049, F-042): pooled -10.7% [-13.5, -8.0] / -13.1% [-16.7, -9.4], 8 / 9 of 9 pairs favour B, reach 100%, accuracy +0.9 points; the expectation (pooled gain 10% to 15%) was met
- **Linked findings:** F-042 (confirmatory); F-041; E-049
- **Paper sections:** to be assigned

## H17 (generated from F-041): with the small CIFAR-10 CNN deep supervision needs fewer FLOPs than the baseline across independent tunings of both

- **Origin:** *generated from a confirmatory finding with a stated limit* (E-048, F-041: H15 inconclusive, B -9.1% [-17.5, -0.5] / -9.0% [-19.8, +1.9] against A2; the tunings of A differ by 13% to 31%). Added on 2026-12-04, before any new tuning or run, so the test is confirmatory.
- **Statement and rule:** as H16, in the setting of D-037 (small plain CNN, 8-16-32 channels, 0.30 M parameters, CIFAR-10, AdamW, 3,000 steps): A tunings C_A1 (t24), C_A2 (t25), C_A3 (t31, new); B tunings C_B1 (t24), C_B2 (t29, new), C_B3 (t30, new); seeds **3600 to 3619**; targets **0.63 and 0.635**; rules (a) to (d), margin 5%, 97.5% intervals, 7 of 9 pairs, reach 80% of B's 60 runs, accuracy -0.3 points.
- **Expectation recorded before the runs:** the CNN is the harder case: the tunings of A are far apart (13% to 31%), so the pooled gain over A should be larger than H15's (about 10% to 20%) while the tuning-level guard (b) is the likely failure point; probability of supported about 0.35 to 0.5. A fresh-seed replication of H15's own comparison (C_B1 against C_A2, 20 new seeds) is part of the report (descriptive; pooling it with the seeds of prereg-v5 is not part of this plan).
- **Limits stated in advance:** this small CNN only (66% accuracy); three tunings per arm; the new A tuning t31 and the new B tunings t29, t30 are drawn with the same protocol as t24 and t25.
- **Status:** **supported** (2026-12-06, E-049, F-042): pooled -24.5% [-34.6, -13.4] / -30.4% [-38.8, -20.9], 8 / 9 of 9 pairs favour B, reach 100%, accuracy +2.0 points; supported as expected (probability 0.35 to 0.5) but with a larger pooled gain than predicted (10% to 20%), because two of the three tunings of A are poor
- **Linked findings:** F-042 (confirmatory); F-041; E-049
- **Paper sections:** to be assigned

## Roles of the groups of `prereg-v6` (D-039, `configs/prereg_v6_plan.yaml`)

Seeds 3500 to 3519 (setting G, MLP) and 3600 to 3619 (setting C, CNN), paired within a setting, 3,000 steps, 12 groups, 240 runs. Six new tunings first (tags t26 to t31, `docs/notes/prereg-v6.md`), then the plan: reference = a tuning of A (G_A1, G_A2, G_A3, C_A1, C_A2, C_A3), primary = a tuning of B (G_B1, G_B2, G_B3, C_B1, C_B2, C_B3). Every group counts equally; the two settings are analysed separately; there is no pooled verdict.

---

## H18 (proposed with prereg-v7): on ResNet-class networks the selective pass (S30) saves FLOPs

- **Origin:** C-39, C-43, C-46 (the CIFAR-10 results on networks of 54% to 66% accuracy). Written before any ResNet run.
- **Statement:** With A1's hyperparameters, S30 needs fewer FLOPs than the baseline to reach the targets, on R-GN (H18a) and on R-BN (H18b).
- **Metrics and rule:** S30 reaches both targets in at least 80% of 20 seeds and needs at least 15% fewer FLOPs than both the pooled A and A1, 99.2% paired-bootstrap intervals excluding zero, at both targets; refuted if the interval excludes every gain of 15%; otherwise inconclusive. H18b is read with H22.
- **Expectation recorded before the runs:** supported: H18a 0.15, H18b 0.10.
- **Limits stated in advance:** two ResNet-20 networks on CIFAR-10 only; FLOPs, not wall-clock; one tuning for each method arm. On R-BN the backward pass is approximate.
- **Status:** not yet tested (design approved 2026-12-29, D-049; locked only by the tag `prereg-v7`)
- **Linked findings:** none yet
- **Paper sections:** `paper/tmlr/main.tex`, larger networks

## H19 (proposed with prereg-v7): if S30 saves FLOPs, choosing rows by loss matters

- **Origin:** C-39, C-43, C-46 (the CIFAR-10 results on networks of 54% to 66% accuracy). Written before any ResNet run.
- **Statement:** On a network where H18 is supported, S30 saves FLOPs against random rows at the same kept fraction.
- **Metrics and rule:** S30 needs at least 10% fewer FLOPs than R30 at both targets. Evaluated only if that network's H18 is supported; otherwise R30 against S30 is reported as final accuracy and is not a test.
- **Expectation recorded before the runs:** follows H18.
- **Limits stated in advance:** two ResNet-20 networks on CIFAR-10 only; FLOPs, not wall-clock; one tuning for each method arm.
- **Status:** not yet tested (design approved 2026-12-29, D-049; locked only by the tag `prereg-v7`)
- **Linked findings:** none yet
- **Paper sections:** `paper/tmlr/main.tex`, larger networks

## H20 (proposed with prereg-v7): tuned Selective-Backprop saves FLOPs on ResNet-class networks

- **Origin:** C-39, C-43, C-46 (the CIFAR-10 results on networks of 54% to 66% accuracy). Written before any ResNet run.
- **Statement:** SBT2 (beta 2) needs fewer FLOPs than the baseline, on R-GN (H20a) and R-BN (H20b).
- **Metrics and rule:** As H18 against the pooled A only (15%, reach 80%, 99.2% intervals), every selection pass charged. SBT1 is reported and is not decisive.
- **Expectation recorded before the runs:** supported: H20a 0.15, H20b 0.10.
- **Limits stated in advance:** two ResNet-20 networks on CIFAR-10 only; FLOPs, not wall-clock; one tuning for each method arm.
- **Status:** not yet tested (design approved 2026-12-29, D-049; locked only by the tag `prereg-v7`)
- **Linked findings:** none yet
- **Paper sections:** `paper/tmlr/main.tex`, larger networks

## H21 (withdrawn before the lock, 2026-12-29)

- Deep supervision on ResNet-class networks. Proposed in the prereg-v7 draft; removed because the paper this plan serves covers selective backward passes only (D-049). No run was made. The number is not reused.

## H22 (proposed with prereg-v7): the approximate BatchNorm backward does not change what R-BN learns (verification)

- **Origin:** C-39, C-43, C-46 (the CIFAR-10 results on networks of 54% to 66% accuracy). Written before any ResNet run.
- **Statement:** Ac ends at the same accuracy as A1.
- **Metrics and rule:** Ac minus A1 in final validation accuracy has a paired interval inside [-0.5, +0.5] points. If not, S30, S30T and R30 on R-BN are reported as confounded by the approximation.
- **Expectation recorded before the runs:** supported: 0.6.
- **Limits stated in advance:** R-BN only.
- **Status:** not yet tested (design approved 2026-12-29, D-049; locked only by the tag `prereg-v7`)
- **Linked findings:** none yet
- **Paper sections:** `paper/tmlr/main.tex`, larger networks

## H23 (proposed with prereg-v7): with its own tuning the selective pass saves FLOPs on ResNet-class networks

- **Origin:** C-39, C-43, C-46 (the CIFAR-10 results on networks of 54% to 66% accuracy). Written before any ResNet run. Added so that a failure of S30 cannot be put down to inherited hyperparameters.
- **Statement:** S30T needs fewer FLOPs than the baseline, on R-GN (H23a) and R-BN (H23b).
- **Metrics and rule:** As H20: at least 15% fewer FLOPs than the pooled A at both targets, reach 80%, 99.2% intervals. H23b is read with H22.
- **Expectation recorded before the runs:** supported: H23a 0.20, H23b 0.15 (proposed values; the researcher may change them before the tag).
- **Limits stated in advance:** two ResNet-20 networks on CIFAR-10 only; FLOPs, not wall-clock; one tuning for each method arm.
- **Status:** not yet tested (design approved 2026-12-29, D-049; locked only by the tag `prereg-v7`)
- **Linked findings:** none yet
- **Paper sections:** `paper/tmlr/main.tex`, larger networks

## Hypothesis template (for new entries)

```
## H<N>: <statement>
- Metric(s):
- Success threshold: <value>   (pre-registered on YYYY-MM-DD, git tag prereg-v1; post-hoc changes marked)
- Status: open | supported | refuted | inconclusive
- Linked findings: F-...
- Paper sections: ...
```
