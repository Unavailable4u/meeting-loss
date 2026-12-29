# Drift Log

Every time the work moves away from what the plan, hypotheses, or paper say, record it here (see `docs/GUIDE.md`, Section 4 for the trigger list, procedure, and change-propagation matrix). Template: `docs/templates/drift-entry.md`. Never delete entries.

---

## DR-001: Phase 1 lever changed from optimizer/architecture to the meeting loss (loss and gradient-signal lever); timeline replaced
- Date: 2026-10-21
- Trigger: 9 (pivot to a different idea) and 4 (scope change), applied at project setup
- What changed: before: Phase 1 = optimizer and architecture levers, 12-week timeline (proposal, `reference/01`). After: Phase 1 = the meeting loss added next to backpropagation (loss/gradient-signal lever), 10-week staged timeline (`GUIDE.md`, `PLAN.md`). Optimizer ideas 1 to 3 from `reference/02` become the designated backup plan.
- Decision recorded: D-009, D-010, D-011
- Docs updated: [x] PLAN  [x] HYPOTHESES  [x] METHOD  [x] FINDINGS (none yet)  [x] LITERATURE  [x] RISKS  [x] CLAIMS  [x] PAPER_DRAFT  [x] FIGURES
- Other: status banner added to the top of `docs/reference/01-proposal-and-starting-guide.md` (content otherwise frozen); `GUIDE.md` changelog entry v1.1.
- Experiments invalidated or needing rerun: none (no experiments yet)

## DR-002: Reading sprint changed the contribution framing, arm set, and tuning protocol; exploratory/confirmatory rule added
- Date: 2026-10-21
- Trigger: 7 (related work overlaps the claim), 2 (method change), 3 (baselines and tuning protocol change), 8 (variants to explore)
- What changed: before: "meeting loss" presented as the idea, arms A to D, 20 trials per arm, constant learning rate, no noise-floor check. After: contribution reframed as a compute-matched study of a TP-style auxiliary target (D-012); arms A to F plus three pre-listed variants of D and one baseline-implementation variant of B (D-013); 25 trials, schedules, activation as hyperparameters, re-tuning noise floor, 10 final seeds (D-014); exploratory versus confirmatory labeling (D-015); DSN used as specification only (D-016).
- Decision recorded: D-012, D-013, D-014, D-015, D-016 (D-004 partly and D-005 superseded)
- Docs updated: [x] PLAN  [x] HYPOTHESES  [x] METHOD (v1.1)  [x] FINDINGS (F-001, F-002 from E-001)  [x] LITERATURE  [x] RISKS  [x] CLAIMS  [x] PAPER_DRAFT  [x] FIGURES (unchanged)  [x] GUIDE (v1.2)  [x] DOCUMENT_MAP and README (docs/notes/)
- Experiments invalidated or needing rerun: none. E-001 (untuned arm A) stays valid as baseline characterization; it will be superseded as the baseline by the tuned arm A from the D-014 protocol.

## DR-003: Tuning protocol made executable: selection score, sweep horizon, seed sets, tie-break
- Date: 2026-10-22
- Trigger: 3 (tuning protocol), as a refinement of D-014; no number in D-014 changed
- What changed: before: D-014 listed 25 trials, 2 selection seeds and the search ranges, but not the selection score, the run length, the seed sets or a tie-break. After: D-017 fixes them (mean FLOPs-to-0.975 over 2 seeds with misses scored at full budget, 3,000-step sweeps, selection seeds of at least 100, tie-break on late accuracy). The script also fills gaps in the ranges (D-017 point 6), provisionally.
- Decision recorded: D-017
- Docs updated: [x] PLAN  [ ] HYPOTHESES (no change)  [ ] METHOD (no change)  [x] DECISIONS  [x] EXPERIMENT_LOG (E-003 added; no comparison invalidated)  [x] FINDINGS (F-004)  [x] RISKS (R-10 count, R-18)  [ ] CLAIMS (no change)  [ ] PAPER_DRAFT (the setup section needs D-017 once results exist)
- Experiments invalidated or needing rerun: none. No sweep had been run before D-017.

## DR-004: Definition of "reaching a target" changed from first crossing to two consecutive evaluations; control F found nearly inert
- Date: 2026-10-22
- Trigger: 3 (tuning protocol, refinement of D-017), 6 (the F measurement contradicts the D-013 remark that F is informative under SGD); change-propagation row "Metric definition"
- What changed: before: a run reached a target at the first evaluation at or above it (D-017 point 1, `steps_to_target`, E-001 and F-002 step counts); control F was expected to be informative under SGD with momentum (D-013). After: two consecutive evaluations at or above the target, in selection, in `steps_to_target` and in the H1/H2/H5 metrics (D-018); control F is a negative control (F-005, R-19).
- Decision recorded: D-018
- Docs updated: [x] PLAN  [x] HYPOTHESES (H1 metric wording; before the lock, not post-hoc)  [ ] METHOD (no change: it already says an exact-gradient component only rescales the gradient; the measured scale is in F-005)  [x] DECISIONS  [x] EXPERIMENT_LOG (note on E-004; no run invalidated)  [x] FINDINGS (F-005, F-006)  [x] RISKS (R-18, R-19)  [ ] CLAIMS (none)  [ ] FIGURES (none)  [ ] PAPER_DRAFT (the setup section must state the rule once results exist)
- Experiments invalidated or needing rerun: none. Under the new rule the E-004 winners change for arm A (t19 to t09) and control E (t06 to t23); the other four are unchanged. The old selection files are marked superseded.

## DR-005: Stage 3 pre-registration finalized: three-way outcome rule, 97.5% intervals, 20 seeds for the decisive groups, new hypothesis H6, gating of H2 and H5
- Date: 2026-10-23
- Trigger: 1 (hypothesis wording and thresholds), 3 (final-seed counts of D-014; evaluation protocol), 8 (new hypothesis from an exploratory finding, F-007)
- What changed: before: H1 was "supported" at a 15% gain with a paired 95% interval excluding zero at 2 targets, and had no stated rule for a null result; 10 final seeds per group (D-014); no H6; H2 and H5 ungated. After (D-019): a three-way outcome (supported / refuted / inconclusive) with a 97.5% interval and a 15% margin at 0.97 and 0.975, both targets agreeing, and the gain exceeding the A re-tuning shift; 20 seeds for A, D, B and A2, 10 for the other groups; H6 (B vs A) added and labeled as generated from F-007; H2 and H5 gated on H1; V1 to V3, B-code, C, E, F and A2 descriptive; the E refinement pre-registered conditional on H1; F pre-registered as a negative control. All before any final seed was run, so none of it is post-hoc.
- Decision recorded: D-019 (D-003 superseded; D-007 and D-014 noted)
- Docs updated: [x] PLAN  [x] HYPOTHESES  [ ] METHOD (no change)  [x] DECISIONS  [x] EXPERIMENT_LOG (E-007)  [ ] FINDINGS (no new finding)  [x] RISKS (R-20)  [x] CLAIMS (C-01, C-02, C-06 wording; C-08 added)  [ ] FIGURES (none)  [ ] PAPER_DRAFT (the setup section must state D-018, D-019 and the origin of H6 once results exist)  [x] GUIDE (changelog 1.3, Sections 4 and 5, Stage 3 gate row)  [x] scripts/README  [x] CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none. The tuning results are unchanged.

## DR-006: Status lines of the locked HYPOTHESES.md updated after the Stage 3 results; analyses not pre-registered
- Date: 2026-10-23
- Trigger: change to a file under the `prereg-v1` lock (`docs/HYPOTHESES.md`), made to record outcomes (not a change of any pre-registered hypothesis, threshold, rule or seed set); analyses added after seeing the results
- What changed: before: Status lines of H1 to H3, H5 and H6 read "open". After: H1 refuted, H6 refuted, H2 and H5 not tested (gated), H3 supported on the alignment threshold, each with the finding IDs. The statements, metrics, thresholds, gating and roles of D-019 are untouched (the diff against the tag is limited to Status and Linked-findings lines). Not pre-registered and therefore exploratory: comparisons of D and B against the second tuning of A (A2), the 0.98 analysis for B, the selection-to-final comparison, the Spearman correlation of alignment with speedup, and the two readings of "after warm-up" for H3 (the threshold was pre-registered, the warm-up length was not). The CLI also prints a verdict label for descriptive groups; they decide nothing (D-019).
- Decision recorded: none (D-019 stands; the gate decision will be D-020)
- Docs updated: [x] PLAN  [x] HYPOTHESES (status lines only)  [ ] METHOD (no change)  [ ] DECISIONS  [x] EXPERIMENT_LOG (E-008; note on E-007)  [x] FINDINGS (F-009 to F-011)  [x] RISKS (R-20 outcome, R-21)  [x] CLAIMS (status of C-01, C-03 and C-08 changed; C-02 and C-06 annotated as not tested; C-09 added)  [ ] FIGURES (none yet)  [ ] PAPER_DRAFT (not started for results)
- Experiments invalidated or needing rerun: none.

## DR-007: New arm `selective` added to the locked `src/` after `prereg-v1`; pilot E-010 run outside the Stage 3 plan
- Date: 2026-10-25
- Trigger: change to files under the `prereg-v1` lock (`src/flops.py`, `src/model.py`, `src/train.py`, new `src/selective.py`); GUIDE Section 4 trigger 8 (a variant or arm not in the plan) and, if the line is continued, trigger 9 (pivot)
- What changed: before: arms base, deepsup, ae, meet, meet_ao, meet_frozen and meet_grad; `flops_per_step` and `run` took `step * fps` as cumulative FLOPs. After: an eighth arm `selective` (hand-written backward on the highest-loss or random rows, `src/selective.py`); `flops_per_step` takes an optional `step` and handles the new arm; `run` logs cumulative FLOPs per step (identical to `step * fps` for every other arm because there is no warm-up phase for them). No Stage 3 hypothesis, threshold, rule, seed set or tuned config was changed. `scripts/run_final.py` would now refuse to start under its lock check (it also fails because of the status lines changed in DR-006); a later final run needs `--allow-changed` or a new tag.
- Decision recorded: D-021 (proposed; D-020 stays reserved for the gate / Stage 4 decision)
- Docs updated: [x] PLAN  [ ] HYPOTHESES (no hypothesis yet; a test needs a new one before `prereg-v2`)  [ ] METHOD (not changed: the new arm is described in `docs/notes/selective-backward-pilot.md`)  [x] FINDINGS (F-012)  [ ] LITERATURE (citations still to verify)  [ ] RISKS  [ ] CLAIMS (none)  [ ] PAPER_DRAFT  [ ] FIGURES
- Experiments invalidated or needing rerun: none. Evidence that the old arms are unchanged: the full test suite passes (87 tests, of which 66 predate the change); the pilot's arm A logged 465.2 GFLOPs over 3,000 steps, which equals 3,000 times the pre-existing analytic count of 155,058,176 per step. Not yet done: rerun one Stage 3 arm-A seed on the current code and compare its validation curve with its raw log (a verification entry, E-002 style). **Update 2026-10-25:** done, see E-011 (attempt 2 PASS, bit-identical; attempt 1 had failed because of a different torch thread count).

## DR-008: Paper reframed from a positive-claim study to a protocol, a negative result with its mechanism, and a conditional selective-backward result; claims register extended
- Date: 2026-10-25
- Trigger: GUIDE Section 4 trigger 9 (pivot) for the paper: the Stage 3 outcome (H1 and H6 refuted) removed the premise of the original draft skeleton
- What changed: before: `paper/PAPER_DRAFT.md` was a skeleton for a positive efficiency claim (claims C-01, C-02, C-04, C-06). After: one living draft whose headline does not depend on a positive result, `paper/PAPER_PLAN.md` (one paper and the split triggers), claims C-10 to C-25 added to `paper/CLAIMS.md` (existing rows C-01 to C-09 unchanged), figures FIG-07 to FIG-10 planned, bibliography entries added (each marked for verification). No experiment, hypothesis, threshold, seed set or tuned config was changed.
- Decision recorded: D-020 (proposed)
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS  [ ] LITERATURE (citations still to verify)  [ ] RISKS  [x] CLAIMS  [x] PAPER_DRAFT  [x] FIGURES
- Experiments invalidated or needing rerun: none.
## DR-009: Four further independent tunings of arm A proposed as the reference set for `prereg-v2` (proposed with D-022)
- Date: 2026-10-25
- Trigger: GUIDE Section 4 trigger 3 (baselines and tuning protocol: additional tuning passes), as a refinement of D-014 point 3 (re-tuning noise floor); not yet in force
- What changed: before: two tunings of arm A (t1, t2); one fresh tuning (t5) planned for `prereg-v2` (prep note, decision 2). After, if D-022 is accepted: four further tunings (t5 to t8) selected under the unchanged D-017 and D-018 rules, a noise-floor outcome fixed in advance, and a reference-baseline choice for H7 left OPEN. No number of D-014, D-017, D-018 or D-019 changes, no Stage 3 result or config is touched.
- Decision recorded: D-022 (proposed)
- Docs updated: [x] PLAN  [ ] HYPOTHESES (H7 is not written yet)  [ ] METHOD  [x] DECISIONS  [x] EXPERIMENT_LOG (E-011 attempt 2, verification)  [ ] FINDINGS  [x] RISKS (R-21 mitigation)  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DOCUMENT_MAP, `docs/notes/baseline-tunings-plan.md`, CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none.

## DR-010: New arm `meet_rho` added to `src/model.py` for check G0 (dose-response); Stage 3 arms untouched
- Date: 2026-10-26
- Trigger: GUIDE Section 4 trigger on changes to locked code paths (D-019 locks `src/` as of `prereg-v1`); the change implements check G0 of `docs/notes/mechanism-dose-response.md`, part of the Stage 4 plan accepted as D-020
- What changed: before: arms A to F, V1 to V3, B-code and S. After: arm `meet_rho` is added to `ARMS`, with its own `G` in `MeetNet.__init__` and its own branch in `compute_losses` (placed before `meet_grad`); `src/train.py` logs alignment and `h_var` for it. No existing branch was edited, `MEET_ARMS` is not extended, and the FLOP counter is unchanged (it counts what autograd runs; a unit test checks the analytic overhead). New files: `exploratory/dose.py`, `scripts/run_dose_response.py`, `configs/dose/mr1_rho*.yaml`, `tests/test_dose.py`; `tests/test_variants.py` gets `rho` and `rho_warmup_steps` in its shared config so that the loops over `ARMS` cover the new arm. No hypothesis, threshold, seed set, tuned config or tag is changed.
- Decision recorded: D-020 (accepted)
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD (the arm is described in `docs/notes/mechanism-dose-response.md`)  [ ] FINDINGS (no result yet)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [x] `scripts/README.md`, `CLAUDE.md` (test count)
- Experiments invalidated or needing rerun: none. Evidence that the old arms are unchanged: the full suite passes (133 tests, 115 of which predate the change), and the new test shows that `meet_rho` with `rho = 0` reproduces arm A's validation and task-loss curves exactly on synthetic data. **Update 2026-10-26:** the regression check was run on the patched code (commit 2127dea) and passed bit for bit (E-011 attempt 3); the G0 run followed (E-013). **Follow-up checks G1 and G2 (2026-10-26):** new tags in `exploratory/dose.py` and new configs only; nothing under `src/` changes, so no further drift entry.

## DR-011: Design of `prereg-v2` fixed in D-023 (two-tier hypothesis, extra baseline tunings, a fully tuned small-batch arm, tuned S as a secondary)
- Date: 2026-10-26
- Trigger: GUIDE Section 4 triggers 2 and 3 (hypotheses and baselines, tuning protocol): a new confirmatory test with additional tuning passes and a tuning horizon (8,000 steps for batch 48) that differs from D-014's 3,000
- What changed: before: D-021 and D-022 proposed, with the reference baseline, the margin, the number of tunings and S's settings OPEN. After: D-023 accepted: H7a (S30 versus A1, 15%, D-019 rule with the shift rule) and H7b (S30 versus the fully tuned best small batch, margin 0%), K = 4 further tunings of A, a 25-trial tuning of batch 48 at 8,000 steps, S30 primary with A1's hyperparameters, S tuned once as a secondary, fractions 0.3 (primary) and 0.2. No number of D-014, D-017, D-018 or D-019 changes for the arms already tuned; the horizon of 8,000 steps applies only to the batch-48 sweep and its final runs, and equals 3,000 steps in samples. No Stage 3 result, tuned config, hypothesis or tag changes. `docs/HYPOTHESES.md` is not edited yet (locked by `prereg-v1`); the hypotheses go into it in the `prereg-v2` lock commit.
- Decision recorded: D-023 (accepted); D-021 and D-022 accepted with it
- Docs updated: [x] PLAN  [ ] HYPOTHESES (at the lock)  [ ] METHOD  [ ] FINDINGS  [ ] LITERATURE  [x] RISKS (R-21 unchanged: addressed by the design)  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS, `docs/notes/selective-backward-prereg-prep.md`, `docs/notes/baseline-tunings-plan.md`
- Experiments invalidated or needing rerun: none. Code under `src/` is not changed by this entry; the code changes it requires will get their own drift line or entry when made.

- Update (2026-10-27, code for DR-011): changes under `src/`: `src/sweep.py` (sweep arms `base_b48` and `selective30`, per-arm horizon `ARM_STEPS`, `expected_steps`, `check_protocol(..., arms)`, `shift_value`), `src/final.py` (`plan_meta`, `load_plan` with a seed block, group horizons, `allow_missing`, new roles `reference`, `control`, `shift`), new `src/prereg2.py` (derived configs, `h7`, `noise_floor`). New files: `configs/prereg_v2_plan.yaml`, `configs/prereg_v2/*.yaml`, `scripts/analyze_prereg2.py`, `scripts/make_prereg2_configs.py`, `tests/test_prereg2.py`; `scripts/run_sweep.py` (default horizon per arm) and `scripts/run_final.py` (lock tag, output directory and locked paths from the plan) changed. No Stage 3 arm, loss, FLOP counter, config or result changes; the Stage 3 plan loads and runs as before (its tests are unchanged and pass: 180 tests in total, 39 of which are new since the track S looks). The sweeps already run (t1 to t8) use code paths whose behaviour is unchanged (their trial draws depend on (tag, arm) only). **Still to do by the researcher (needs MNIST):** `python scripts/verify_regression.py` on the patched code; log it as a verification entry.

## DR-012: Lock commit of `prereg-v2`: hypotheses H7a and H7b added to `docs/HYPOTHESES.md`, arm S and the new groups described in `docs/METHOD.md`
- Date: 2026-10-27
- Trigger: change to two files locked by `prereg-v1` (`docs/HYPOTHESES.md`, `docs/METHOD.md`), by addition only, before any seed of the `prereg-v2` plan; the same procedure as H6 (D-019, 2026-10-23)
- What changed: before: H1 to H6 and the Stage 3 method; after: H7a (S30 against A1, margin 15%, shift rule `max_gain`) and H7b (S30 against the tuned batch-48 arm, margin 0%) with the roles of the groups, and a section "v1.2 additions" in `docs/METHOD.md` describing arm S, its FLOP counting and the small-batch arm. The header comment of `configs/prereg_v2_plan.yaml` now says locked. No existing hypothesis, rule, threshold, config, seed or result of `prereg-v1` was changed; `src/` was not touched by this commit.
- Decision recorded: D-023 (design), `docs/notes/prereg-v2-plan.md` (shift rule `max_gain`, decided 2026-10-27)
- Docs updated: [x] PLAN  [x] HYPOTHESES  [x] METHOD  [ ] FINDINGS (no result yet)  [ ] LITERATURE (citations of selective backprop still to verify before any claim)  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES
- Experiments invalidated or needing rerun: none. Regression check of the code that will be locked: E-011 attempt 4 PASS (bit-identical); 180 tests pass.


## DR-013: Status lines of the locked HYPOTHESES.md updated after the `prereg-v2` results; claims C-21 and C-27 restated to the locked rules
- Date: 2026-10-27
- Trigger: change to a file under the `prereg-v2` lock (`docs/HYPOTHESES.md`), made to record outcomes (not a change of any pre-registered hypothesis, threshold, rule, shift rule, group or seed set); same procedure as DR-006
- What changed: before: the Status lines of H7a and H7b read "open". After: both read "supported" with the numbers and the finding IDs, and the Linked-findings lines name F-019 and E-022. The statements, metrics, margins, shift rule and roles of D-023 are untouched (the diff against the tag is limited to Status and Linked-findings lines). `paper/CLAIMS.md`: C-21 was written before the test as "against the best of the tuned baselines" and is restated to what H7a tests (S30 against A1, with the re-tuning shift); C-27 is new (H7b); C-13 and C-22 are annotated. Not pre-registered and therefore exploratory: the per-seed counts (20 of 20), the per-seed ratios, the independent recomputation with separate code, the comparison of S30 against the best further tuning of A on these seeds, and the 95% interval check.
- Decision recorded: none (D-023 stands)
- Docs updated: [x] PLAN  [x] HYPOTHESES (status lines only)  [ ] METHOD (no change)  [ ] DECISIONS  [x] EXPERIMENT_LOG (E-022)  [x] FINDINGS (F-019)  [ ] RISKS (R-21 outcome not yet written)  [x] CLAIMS (C-21, C-27; C-13, C-22 annotated)  [ ] LITERATURE (still to verify)  [ ] FIGURES  [ ] PAPER_DRAFT
- Experiments invalidated or needing rerun: none.

## DR-014: Additive change to the locked `src/` for the Improve track: Selective-Backprop arm, gradient-norm score and kept-fraction schedules
- Date: 2026-10-27
- Trigger: change to files under the `prereg-v2` lock (`src/model.py`, `src/flops.py`, `src/selective.py`, `src/train.py`, new `src/sb.py`), made under D-024 (additive only) for D-025; `scripts/run_final.py` on the `prereg-v2` plan will now report changed locked files, by design (D-024)
- What changed: before: arms base, deepsup, ae, meet family, meet_grad, meet_rho and selective; the selective step ranked rows by loss, had a fixed kept fraction and no row-count argument. After: an arm `sb` (new network identical to arm A's; `src/sb.py`, its own loop called from the first lines of `run`), `selective_step` takes optional `k`, `frac` and `stats` and the config keys `sel_score` and `sel_schedule` (osgd, linear), `flops_per_step` takes an optional `k`, and `run` prices each step by the rows actually kept when a schedule is set. Every default reproduces the old behaviour: no existing config sets the new keys. No existing arm, loss, FLOP count, config or result was changed.
- Decision recorded: D-024 (rules for `src/` changes), D-025 (accepted; arms and reference)
- Docs updated: [x] PLAN  [ ] HYPOTHESES (none yet; the plan is exploratory)  [ ] METHOD (the arms are described in `docs/notes/improve-reference-arms.md` and the headroom plan; `docs/METHOD.md` is locked and gets them at the lock commit of `prereg-v3`)  [ ] FINDINGS  [x] LITERATURE  [x] DECISIONS (D-025)  [ ] RISKS  [ ] CLAIMS  [x] ledger
- Experiments invalidated or needing rerun: none. Evidence that the old arms are unchanged: on synthetic data the logs (steps, FLOPs, validation accuracy, loss, k, alignment, mid-state variance) of 11 arm configurations (base, deepsup, ae, meet, meet_ao, meet_frozen, meet_grad, meet_rho, selective top with warm-up, selective random, selective with all rows) are identical before and after the change, compared exactly; the full test suite passes (210 tests, of which 180 predate the change); deliberately breaking three details of `src/sb.py` (an uncharged selection forward pass, a non-strict percentile, an update on the whole queue) makes the new tests fail. Still to do by the researcher: the real-MNIST regression check `python scripts/verify_regression.py` (E-011 attempt 5), which must pass before any headroom run is trusted.
- Update 2026-10-28: the real-MNIST regression check passed (E-011 attempt 5, bit-identical to the Stage 3 log of arm A seed 0); the 150 runs of E-024 were made on the checked code (commit 15e4277c).

## DR-015: Additive option `sel_scale` in `src/selective.py` for look 2 of the Improve track
- Date: 2026-10-28
- Trigger: change to a file under the `prereg-v2` lock (`src/selective.py`), made under D-024 (additive only) for the gradient-scale question of `docs/notes/improve-look2-plan.md`
- What changed: before: the kept rows' gradient was always divided by the batch size B. After: `sel_scale` ("B", the default, unchanged; or "k", divided by the number of kept rows, as in Ordered SGD); the two are equal when all rows are kept. One line of `selective_step` and its docstring; nothing else in `src/`. No existing config sets the key.
- Decision recorded: D-024 (rules for `src/` changes), D-025
- Docs updated: [x] PLAN  [ ] HYPOTHESES (none; look 2 is exploratory)  [ ] METHOD (locked; the option is described in the look 2 plan and gets into METHOD at the lock commit of `prereg-v3` if used)  [ ] FINDINGS  [ ] LITERATURE  [ ] DECISIONS  [ ] RISKS  [ ] CLAIMS  [x] ledger
- Experiments invalidated or needing rerun: none. Evidence that existing behaviour is unchanged: on synthetic data the logs of 16 configurations (the 11 of DR-014 plus selective with the gradient-norm score, the Ordered-SGD schedule, the linear schedule, and Selective-Backprop with and without priming) are identical before and after the change, compared exactly; the new tests pin `sel_scale` "k" to the autograd gradient of the mean over the kept rows and "B" to the sum over the kept rows divided by the batch size, and show that the two coincide when all rows are kept. Still to do by the researcher: `python scripts/verify_regression.py` on real MNIST (E-011 attempt 6) before the look 2 runs are trusted; the path of arm A does not use the changed line, so a pass is expected.
- Update 2026-10-29: the real-MNIST regression check passed (E-011 attempt 6, bit-identical to the Stage 3 log of arm A seed 0, run header `git_commit` a2d1499e); the 120 runs of E-025 were made on the checked code (all headers a2d1499e, `git_dirty` false). `sel_scale: k` was used in two groups (S20k, S20w0k) and showed no effect by rule R4; METHOD gets no description of it unless a later plan uses it.

## DR-016: Two sweep arms in `src/sweep.py` for the Improve track: `sb` (tag t11) and `selective20w0` (tag t12)
- Date: 2026-10-29
- Trigger: change to a file under the `prereg-v2` lock (`src/sweep.py`), made under D-024 (additive only) for the tuning of Selective-Backprop (`docs/notes/improve-sb-tuning.md`)
- What changed: before: sweep arms base, deepsup, deepsup_code, ae, meet, base_lowlr, meet_grad, meet_noise, meet_ao, meet_frozen, base_b48, selective30. After: two further entries in the registry `SWEEP_ARMS` (`sb`: arm `sb` with `sb_beta` 2.0 and `sb_history` 1,024 and arm A's four-dimensional search space; `selective20w0`: arm `selective` at kept 0.2 without warm-up, same search space) and a comment. Nothing else in `src/sweep.py`, and no other file in `src/`, changed.
- Decision recorded: D-024 (rules for `src/` changes), D-025
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS  [ ] LITERATURE  [ ] DECISIONS  [ ] RISKS  [ ] CLAIMS  [x] notes (`improve-sb-tuning.md`, `prereg-v3-proposal.md`)
- Experiments invalidated or needing rerun: none. Evidence that existing behaviour is unchanged: the sampled trials (three tags) and one built config of every pre-existing sweep arm, and the protocol horizons, are identical before and after the change, compared exactly; the new tests (`tests/test_sweep_sb.py`) pin the two registry entries, 25 reproducible trials over arm A's four dimensions, the trial config, and that a job of the new arm writes a log whose score is the uncached FLOPs. `src/sweep.py` is not imported by `run`, so the training path (E-011) is not touched and no new regression run is needed.
- Update 2026-10-30: the `sb` sweep (t11) was run on this code (all 50 headers a540829b, `git_dirty` false) and its winner was selected as pre-registered in the protocol note (E-026). `selective20w0` (t12) was not run.

## DR-017: Lock commit of `prereg-v3`: hypotheses H8 to H10 added to `docs/HYPOTHESES.md`, the v1.3 additions to `docs/METHOD.md`, and a new module `src/prereg3.py`
- Date: 2026-10-30
- Trigger: change to two files locked by `prereg-v2` (`docs/HYPOTHESES.md`, `docs/METHOD.md`), by addition only, before any seed of the `prereg-v3` plan; and an addition to `src/` (D-024: new module, no existing file changed); the same procedure as DR-012
- What changed: before: H1 to H7b and the methods up to v1.2; after: H8 (S20w0 against A1, margin 15%, shift `max_gain`), H9 (against S30, 10%) and H10 (against the tuned Selective-Backprop, 15%, uncached count) with their roles, and a section "v1.3 additions" in `docs/METHOD.md` (selection without warm-up, the random control, arm SB and its two FLOP counts, the groups, the interval alpha 0.05 / 3, the secondary readings). New: `src/prereg3.py` (derived configs and the analysis), `scripts/analyze_prereg3.py`, `scripts/make_prereg3_configs.py`, `configs/prereg_v3_plan.yaml`, `configs/prereg_v3/` (six configs), `tests/test_prereg3.py` (14 tests). No existing hypothesis, rule, threshold, config, seed or result of `prereg-v1` or `prereg-v2` was changed; `scripts/analyze_prereg2.py` and `src/prereg2.py` are untouched (`src/prereg3.py` imports `noise_floor` from the latter).
- Decision recorded: D-026 (design), `docs/notes/prereg-v3-plan.md`
- Docs updated: [x] PLAN  [x] HYPOTHESES  [x] METHOD  [ ] FINDINGS (no result yet)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS (nothing changes before the result)  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-026)  [x] notes
- Experiments invalidated or needing rerun: none. No existing training or counting code changed (`git diff` of `src/` against the previous commit shows only the new file `src/prereg3.py`), so no new regression run is needed. Machinery checks: `tests/test_prereg3.py` passes 14 tests in a sandbox without torch; deliberately changing eight details of `src/prereg3.py` (the interval alpha, the H9 margin, the shift on H9, the reference of H9, the warm-up credit, the selective-step cost, the cached key, the credited key) makes tests fail in every case. The full suite was not run in that sandbox; the researcher runs `python -m pytest -q` before the tag.

## DR-018: Status lines of the locked HYPOTHESES.md updated after the `prereg-v3` results; claims C-28 to C-33 added
- Date: 2026-10-31
- Trigger: change to a file under the `prereg-v3` lock (`docs/HYPOTHESES.md`), made to record outcomes (not a change of any pre-registered hypothesis, threshold, rule, shift rule, group, interval or seed set); same procedure as DR-013
- What changed: before: the Status lines of H8, H9 and H10 read "open". After: all three read "supported" with the numbers and the finding IDs, and the Linked-findings lines name F-025, E-027 and F-026. The statements, metrics, margins, interval convention, shift rule, expectations and roles are untouched (the diff against the tag is limited to Status and Linked-findings lines). `paper/CLAIMS.md`: C-28 (H8), C-29 (H9) and C-30 (H10) are new and confirmatory; C-31 to C-33 are new and exploratory (the non-arithmetic part of the no-warm-up saving and the 10-step warm-up; the tuned Selective-Backprop in updates and FLOPs; the random control); C-21 and C-23 are annotated. `docs/RISKS.md`: R-22 (FLOPs, not time) added. Not pre-registered and therefore exploratory: the per-seed counts and ratios, the independent recomputation with separate code, the other interval conventions, the contrasts among descriptive groups, and the pooling over the three groups of seeds (`tracks/improve/prereg3_extra.py`).
- Decision recorded: none (D-026 stands)
- Docs updated: [x] PLAN  [x] HYPOTHESES (status lines only)  [ ] METHOD (no change)  [ ] DECISIONS  [x] EXPERIMENT_LOG (E-027)  [x] FINDINGS (F-025, F-026)  [x] RISKS (R-22)  [x] CLAIMS (C-28 to C-33; C-21, C-23 annotated)  [ ] LITERATURE (still to verify)  [ ] FIGURES  [ ] PAPER_DRAFT
- Experiments invalidated or needing rerun: none.

## DR-019: Additions to `src/` for the root-cause checks: oracle module, five arms, two sweep arms; two existing generic tests extended
- Date: 2026-11-26
- Trigger: change under `src/` (new module `src/oracle.py`; additions to `src/model.py`, `src/train.py`, `src/diagnostics.py`, `src/sweep.py`), after the locks of `prereg-v3`; the same procedure as DR-016
- What changed: before: arms base, deepsup, ae, meet, meet_ao, meet_frozen, meet_grad, selective, meet_rho, sb; sweep arms as in DR-016. After: also `meet_oracle`, `meet_replace`, `meet_replace_frozen`, `meet_replace_oracle`; `compute_losses` dispatches the replacement arms before `h = model.low(x)` and adds an `elif` for `meet_oracle`; the training log branch and the alignment diagnostic accept the new arms; sweep arms `base_tanh` (t13) and `meet_replace` (t4); `sample_trials` drops a dimension whose extra spec is `None`. Existing tests extended without changing their meaning: `tests/test_variants.py` (shared config gets `oracle_type`, `oracle_rho`) and `tests/test_sweep.py` (`test_sampled_values_are_inside_the_d014_ranges` skips `None` dimensions).
- Decision recorded: D-028
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS (no result yet)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS (nothing changes before the result)  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-028)  [x] notes (`mechanism-root-cause.md`)  [x] scripts/README.md  [x] CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none. Existing arms are untouched: the new branches run only for the new arm names, and the existing sweep arms' trials and configs are bit-identical (42 digests of (trials, config) recorded before the change, `tests/fixtures/sweep_digests_before_dr019.json`). The 244 existing tests pass unchanged apart from the two extensions above. `scripts/verify_regression.py` on real MNIST (E-002 style, DR-007) has NOT been run for this change and must be run before the first check run; add its outcome here.

## DR-020: Results of checks B and D change the status of claims C-12, C-18 and C-19; report chapter 6 corrected
- Date: 2026-11-26
- Trigger: new evidence (E-028 to E-030, F-027 to F-029) that changes claims in `paper/CLAIMS.md`, and a numerical error found in `report/chapters/ch06_mechanism.tex`
- What changed: before: C-18 and C-19 planned with open wording, C-12 stated only the near-inertness of control F, no claim on the tanh baseline. After: C-12 extended with the repaired control F' (supported), C-18 and C-19 filled with the results of checks B and D (weak, exploratory), C-34 added (tuning noise and the tanh baseline, weak); `paper/PAPER_DRAFT.md` v0.3 (abstract sentence, Sec. 3.2, 5.2, 5.5, 6, 7); `paper/PAPER_PLAN.md` split trigger 2 re-checked (not met); FIG-11 and FIG-12 planned; report: chapter 6 gains checks 4 and 5 and a new interpretation, abstract, Sections 1, 9 and 10 updated, `report/scripts/make_tables_oracle.py` writes the two new tables. Correction: chapter 6 gave the meeting gradient's norm as 16 to 21% of the task gradient's "at the tuned weight"; E-012 and F-013 give that as the ratio before the weight 0.005, so it is about 0.1% at the tuned weight (the report now says so; F-013 and the geometry figure were right).
- Decision recorded: none new (D-028 covers the checks; the follow-ups are D-029)
- Docs updated: [x] PLAN (status log, next actions)  [ ] HYPOTHESES (no change)  [ ] METHOD (no change)  [x] FINDINGS (F-027 to F-029)  [ ] LITERATURE  [ ] RISKS  [x] CLAIMS (C-12, C-18, C-19, C-34)  [x] PAPER_DRAFT  [x] FIGURES  [x] EXPERIMENT_LOG (E-028 to E-030)  [x] DECISIONS (D-028 earlier)  [x] report (ch. 1, 6, 9, 10, abstract)
- Experiments invalidated or needing rerun: none. The check B and D logs are valid. `scripts/verify_regression.py` for DR-019 has no recorded run in the repo; DR-019 stays open on that point.

## DR-021: Additions to `src/` for the follow-ups: `replace_bound`, `remove_radial`, sweep arm `meet_replace_rb`
- Date: 2026-11-27
- Trigger: change under `src/` after the locks of `prereg-v3`; the same procedure as DR-016 and DR-019
- What changed: before: replacement arms (`meet_replace`, `meet_replace_frozen`) always used the squared-error meeting term. After: the config key `replace_bound` (`none`, the default and the old code path; `radial`: the meeting gradient at h without its component along h, as a surrogate loss) in both arms; `oracle.remove_radial`; sweep arm `meet_replace_rb` (tag t15); `exploratory/oracle.py` and `scripts/run_root_cause.py` gain tags `mb2` and `md2`. A bounded run logs the surrogate's value as `meet`, not the squared error. New tests `tests/test_followups.py` (22); the existing 304 tests are unchanged.
- Decision recorded: D-029
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS (no result yet)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS (nothing changes before the result)  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-029)  [x] notes (`mechanism-root-cause-2.md`)  [x] scripts/README.md  [x] CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none. With `replace_bound` unset every existing arm takes the old code path (test `test_unbounded_replacement_is_unchanged`; the 42 pinned sweep digests of DR-019 still pass, as does the t4 sweep arm). The real-MNIST `scripts/verify_regression.py` has no recorded run for DR-019 or this entry and should be run before the first follow-up run.

## DR-022: Results of the follow-ups (mb2, md2) change claims C-18, C-19, C-34 and add C-35; F-029's reading amended
- Date: 2026-11-27
- Trigger: new evidence (E-031 to E-033, F-030, F-031) that changes claims in `paper/CLAIMS.md`
- What changed: before: C-18 tanh verdict inconclusive with one tuning of the baseline, C-19 and C-34 as of DR-020, F-029 read the tanh baseline as the reference. After: C-18 extended with the matched-lr tanh result (rule verdict INCONCLUSIVE, matched reading post-hoc), C-19 refers to the bounded replacement, C-34 records that the first tanh baseline was under-tuned by about 16%, C-35 added (bounded replacement in relu); F-030 amends F-029 (F-029 is not deleted: its numbers stand, its use of the t13 baseline as a fair reference does not); `paper/PAPER_DRAFT.md`, `paper/PAPER_PLAN.md`, `docs/PLAN.md`, report chapter 6, abstract and chapters 9 and 10 updated.
- Decision recorded: none new (D-029)
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (F-030, F-031)  [ ] LITERATURE  [ ] RISKS  [x] CLAIMS (C-18, C-19, C-34, C-35)  [x] PAPER_DRAFT  [ ] FIGURES  [x] EXPERIMENT_LOG (E-031 to E-033)  [x] DECISIONS (D-029 earlier)  [x] report
- Experiments invalidated or needing rerun: none are invalid. E-029's tanh comparisons against the t13 baseline (and F-029's arm D figure) should be read with the 16% tuning gap of E-032; they are not rerun. DR-019 and DR-021 still have no recorded real-MNIST `verify_regression.py` run.

## DR-023: Additions to `src/` for the meeting network: `src/meetnet.py`, dispatch in `compute_losses`, `build_model` in `train.run`, sweep arms for t16
- Date: 2026-11-27
- Trigger: change under `src/` after the locks of `prereg-v3`; the same procedure as DR-016, DR-019 and DR-021
- What changed: before: `train.run` always built `MeetNet`; `compute_losses` dispatched on `model.arm`; `build_optimizer` assumed `model.low`; the evaluation logged one accuracy. After: new module `src/meetnet.py` (arms `mn_match`, `mn_fwd`, `mn_table`, `shallow`); `compute_losses` first checks `hasattr(model, "mn_losses")` (existing models do not have it); `train.run` builds the model through `build_model` for those arms only; `build_optimizer` uses an empty lower group when the model has no `low` (identical for every existing arm); `evaluate` takes an optional `readout`; meeting-network runs log `val_acc_<readout>` for each readout; `src/sweep.py` gains the sweep arms of tag t16 (`mn_match`, `mn_fwd`, `mn_noise`, `mn_mh`, `mn_table`, `shallow`, and the k sweep); `tests/test_sweep.py` accepts the new arm family in one assertion; new `exploratory/meetnet.py`, `scripts/run_meeting_net.py`, `tests/test_meetnet.py` (53 tests); the other 326 tests are unchanged and pass.
- Decision recorded: D-030
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS (no result yet)  [ ] LITERATURE (novelty unchecked)  [ ] RISKS  [ ] CLAIMS (nothing changes before the result)  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-030)  [x] notes (`meeting-network.md`)  [x] scripts/README.md  [x] CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none. Existing arms take the old code path (the pinned sweep digests and every earlier test pass). The real-MNIST `scripts/verify_regression.py` has no recorded run for DR-019, DR-021 or this entry and should be run before the first run of this study.

## DR-024: Additions to `src/` for the setting study: `src/datasets.py`, `dataset` key in `get_data`, `train.run` and `sb.run_sb`, sweep arms `f_*`, `analyze.py select` target
- Date: 2026-11-28
- Trigger: change under `src/` after the locks of `prereg-v3`; the same procedure as DR-016, DR-019, DR-021 and DR-023
- What changed: before: `get_data(batch_size, seed, root)` loaded MNIST only; `analyze.py select` defaulted to the target 0.975. After: `src/datasets.py` (registry, targets, the probe rule); `get_data(..., dataset="mnist")` builds the chosen torchvision dataset with its normalisation (MNIST: same constants and split as before); `train.run` and `sb.run_sb` pass `dataset` to `get_data` only when the config has the key; `src/sweep.py` gains `FMNIST_SWEEP_ARMS` (`f_*`: existing sweep arms plus `dataset: fmnist`) and `arm_dataset`; `scripts/analyze.py select` defaults its target to the arms' dataset (0.975 for MNIST arms: unchanged); `exploratory/meetnet.py` functions take a `targets` parameter (default unchanged); template documents `dataset`; new `exploratory/setting.py`, `scripts/run_setting.py`, `scripts/probe_dataset.py`, `tests/test_setting.py` (18 tests); the other 390 tests are unchanged and pass.
- Decision recorded: D-031
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS (no result yet)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS (nothing changes before the result)  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-031)  [x] notes (`setting-fmnist.md`)  [x] scripts/README.md  [x] CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none. For `dataset` unset or `mnist` every code path is the old one (tests; `scripts/verify_regression.py` PASSed bit-identical after DR-023 and should be run once more on real MNIST after this entry; if the log name `results/raw/<date>_verify-regression-t1_base_s0.jsonl` already exists, use `--new-log` on it only when it was written after this change, otherwise move the old file to `results/raw/invalid/` first).

## DR-025: Additions to `src/sweep.py` for setting study 2: sweep arms `selective50w0`, `f_sel20`, `f_sel50`
- Date: 2026-11-28
- Trigger: change under `src/` after the locks of `prereg-v3`; the same procedure as DR-024
- What changed: before: the sweep arms had `selective20w0` and the `f_*` arms of D-031. After: `SWEEP_ARMS["selective50w0"]` (selective, kept fraction 0.5, no warm-up, top rows) and `f_sel20`, `f_sel50` (= `selective20w0`, `selective50w0` plus `dataset: fmnist`; `FMNIST_SELECTIVE_ARMS`, kept apart from `FMNIST_SWEEP_ARMS`, the list of tag t17). No other file under `src/` changed; `exploratory/` and `scripts/` carry the rest (tag f2).
- Decision recorded: D-032
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS (no result yet)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS (nothing changes before the result)  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-032)  [x] notes (`setting-fmnist-selective.md`)  [x] scripts/README.md  [x] CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none. Existing arms are untouched (the dictionary only gains keys; test `test_f2_sweep_arms_are_the_selective_arms_on_fmnist` checks the old arms). A regression check (`scripts/verify_regression.py`) is optional here: no code path of training changed.

## DR-026: Additions to `src/` for check C: `src/deepnet.py`, SGD option, deep selective step, `dims` from `depth`, sweep arms `dp<depth>_*`
- Date: 2026-11-29
- Trigger: change under `src/` after the locks of `prereg-v3`; the same procedure as DR-024 and DR-025
- What changed: before: one network layout (`MeetNet`, 4 layers), AdamW only, a hand-written selective step for 4 layers. After: `src/deepnet.py` (`DeepMLP`, `make_model`); `train.run` builds the model through `make_model` and `build_optimizer` accepts `optimizer: sgd` (momentum, default AdamW and an error for unknown names); `src/selective.py` gains `_selective_step_deep` (used only when the model has `linears`); `src/meetnet.py` `build_model` takes `dims` from `depth` and `width`; `src/sweep.py` gains the arms `dp8_*` to `dp32_*` (`DEEP_SWEEP_ARMS`, `deep_arms`). Configs without `depth` and `optimizer` take the old paths.
- Decision recorded: D-033
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [x] METHOD (v1.4)  [ ] FINDINGS (no result yet)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS (nothing changes)  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-033)  [x] notes (`deep-mlp-sgd.md`)  [x] scripts/README.md  [x] CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none expected. `tests/test_deep.py::test_default_paths_unchanged` checks the old paths and the full suite passes; **run `python scripts/verify_regression.py` (no flag) once after applying the patch** (the run path of `train.run` changed): it must print PASS (bit-identical) before any later run is trusted.

## DR-027: New `src/prereg4.py` (the derived configs and the analysis of H11 to H13 of prereg-v4)
- Date: 2026-11-29
- Trigger: change under `src/` after the locks of `prereg-v3`
- What changed: before: no analysis for prereg-v4. After: `src/prereg4.py` (constants, `derive_config`, `h11_h13`, `acc_diff`), `scripts/analyze_prereg4.py`, `scripts/make_prereg4_configs.py`, `configs/prereg_v4_plan.yaml`, `configs/prereg_v4/{S30,S50,S20}.yaml`. No existing function changed.
- Decision recorded: D-034
- Docs updated: [ ] PLAN  [x] HYPOTHESES (H11 to H13)  [x] METHOD (v1.4)  [ ] FINDINGS (no result yet)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS (C-24 stays open)  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-034)  [x] notes (`prereg-v4.md`)  [x] scripts/README.md  [x] CLAUDE.md
- Experiments invalidated or needing rerun: none. The lock tag `prereg-v4` is created after this entry is committed.

## DR-028: Status lines of H11, H12 and H13 updated after the runs of prereg-v4
- Date: 2026-11-29
- Trigger: `docs/HYPOTHESES.md` is a locked path of `prereg-v4`
- What changed: before: the three `Status` lines read "pending (runs pending)". After: they carry the verdicts of E-040. No other line of `docs/HYPOTHESES.md` changed after the tag (`git diff prereg-v4 HEAD -- docs/HYPOTHESES.md` shows only the three Status lines).
- Decision recorded: D-034
- Docs updated: [x] HYPOTHESES (status)  [x] FINDINGS (F-036)  [x] EXPERIMENT_LOG (E-040)  [x] PLAN  [ ] CLAIMS (C-24 only if the researcher asks)
- Experiments invalidated or needing rerun: none. All runs of E-040 were made before this edit, on the tagged commit.

## DR-029: Probe depths 10, 12 and 14 added to check C after the first probe (candidate set of `DEEP_DEPTHS`, `--replace-depth`)
- Date: 2026-11-29
- Trigger: change under `src/` (`src/sweep.py`) after the first depth probe; a post-hoc amendment of an exploratory rule, disclosed
- What changed: before: candidate depths {8, 16, 24, 32}. The first probe (24 runs, `probe_deep.log`) chose depth 8 with the premise NOT MET (A reached 0.95 at lr 0.03; first/last-layer gradient ratio 1.66; mean GFLOPs 115) and showed that depths 16, 24 and 32 do not train (accuracy 0.104 to 0.110 at every learning rate, ratio about 1e-4 or less). After: candidates {8, 10, 12, 14, 16, 24, 32}; sweep arms `dp10_*`, `dp12_*`, `dp14_*`; `exploratory/deep.py` docstring records the amendment; `scripts/run_depth_probe.py` gains `--replace-depth` (keeps the first `depth.json` as `depth_first_rule.json`, writes the new one with `amended_from`). The rule itself (reach 0.95 in both seeds at some lr, ratio at most 0.1, smallest such depth; premise-not-met and STOP branches) is unchanged. The 24 runs of the first probe are kept and only the 18 new runs are made.
- Why: the first candidate set jumped from a depth without weak backprop to depths that do not train, so it could not find the regime check C asks about; this was decided by the researcher after seeing the probe (answer "Probe depths 10, 12, 14 first").
- Decision recorded: D-033 (amendment, below its Evidence line)
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS (the probe result is logged after the second probe)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-033 amendment)  [x] notes (`deep-mlp-sgd.md`)  [x] CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none (the first probe is not invalidated: it remains the pre-written-rule result, and the extension is reported next to it). prereg-v4 is unaffected (the run and its analysis are finished; the lock covered the runs).

## DR-030: Premise of check C measured at the tuned configs (new script `scripts/deep_grad_ratio.py`, test `tests/test_deep.py`)
- Date: 2026-11-30
- Trigger: change under `scripts/` and `tests/` (no change to `src/`, no change to a rule)
- What changed: added a descriptive script that repeats the probe's gradient-norm measurement (steps 100 to 500 of a 500-step run, seeds 3100 and 3101, arm set to base) at the tuned lr, weight decay, activation, schedule and momentum of each c1 group. It was written after tuning (the tuned arms mostly chose tanh while the probe used relu) and before c1; its output was seen before c1 was run (the researcher ran it first, then c1).
- Result: ratio 3.1 (A), 3.8 (A2), 4.0 (B), 3.3 (S), 0.69 (D; seeds 1.27 and 0.11): the premise (ratio at most 0.1) is not met at the tuned settings (E-042). The decision rules of c1 were not changed; the premise is reported as not met next to the c1 result, and the header "premise MET" of `run_deep.py` refers to the probe.
- Why: to say what c1 tests, instead of assuming the probe's premise carries over to the tuned arms.
- Decision recorded: none (descriptive); D-033 stays as written
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (F-037)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [ ] DECISIONS  [x] notes (`deep-mlp-sgd.md`)  [x] CLAUDE.md (test count 495)
- Experiments invalidated or needing rerun: none

## DR-031: Setting study 3 built, CIFAR-10 on flattened pixels (`src/datasets.py`, `src/data.py`, `src/meetnet.py`, `src/deepnet.py`, `src/sb.py`, `src/sweep.py`, `exploratory/setting.py`, `scripts/run_setting.py`)
- Date: 2026-11-30
- Trigger: change under `src/` (the input size of the networks and the loader now follow the dataset)
- What changed: before: `dataset` was `mnist` or `fmnist`, every network took 784 inputs, the split was 55,000 / 5,000. After: `cifar10` is registered (3,072 inputs, channel-wise normalisation); `input_dim(cfg)` gives 784 for a config without `dataset`, so every earlier config builds the same network; the split is `[len(full) - 5000, 5000]` with the same generator (55,000 / 5,000 for the 60,000-image datasets, the same indices); sweep arms `g_*` and `selective30w0` are added (the dictionary only gains keys); tag `g1` and its rules are added to `exploratory/setting.py`, and `analyze` takes a `tag` (default f1, output unchanged, test `test_f1_analysis_is_unchanged_by_the_g1_machinery`).
- Why: D-035.
- Decision recorded: D-035
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-035)  [x] notes (`setting-cifar-mlp.md`)  [x] CLAUDE.md (test count 528)  [x] scripts/README.md
- Experiments invalidated or needing rerun: none expected. The full suite passes (528 tests) and the MNIST and Fashion-MNIST paths are checked by the existing tests; **run `python scripts/verify_regression.py` (no flag) once on real MNIST after applying the patch** (the data loader and the model constructors changed).

## DR-032: Setting study 3b built (tag g2: `exploratory/setting.py`, `scripts/run_setting.py`, `tests/test_cifar.py`)
- Date: 2026-12-01
- Trigger: new analysis code and a new tag (no change under `src/`)
- What changed: tag g2 with four groups (S20w0, S30w100, R30, S70) and its three pre-written readings; the runner reads the references from the g1 runs as it does for f2 from f1; f1, f2 and g1 are unchanged (tests).
- Why: D-036.
- Decision recorded: D-036
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-036)  [x] notes  [x] CLAUDE.md (test count 532)  [x] scripts/README.md
- Experiments invalidated or needing rerun: none

## DR-033: Setting study 4 built, the small CNN on CIFAR-10 (`src/convnet.py`, `src/selective.py`, `src/datasets.py`, `src/deepnet.py`, `src/sweep.py`, `exploratory/setting.py`, `scripts/run_setting.py`)
- Date: 2026-12-01
- Trigger: change under `src/` (a new network, a new branch of `selective_step`, a new dataset entry, a new branch of `make_model`)
- What changed: before: every network was an MLP. After: the dataset name `cifar10cnn` selects `ConvNet` in `make_model` (any other dataset name builds what it built before); `selective_step` has a new first branch for models with `ops` (only the CNN has it; the MeetNet and deep-MLP branches are untouched); the sweep dictionary gains the keys `c_base`, `c_deepsup`, `c_meet`, `c_sel30`; `analyze` returns `mn = None` when no meeting-network group is present (earlier tags have them, output unchanged: tests); tag h1 is added.
- Why: D-037.
- Decision recorded: D-037
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-037)  [x] notes (`setting-cifar-cnn.md`)  [x] CLAUDE.md (test count 562)  [x] scripts/README.md
- Experiments invalidated or needing rerun: none expected. The full suite passes (562 tests). Run `python scripts/verify_regression.py` (no flag: it reruns the old MNIST run and compares) once on real MNIST after applying the patch (as for DR-031).

## DR-034: prereg-v5 built (new `src/prereg5.py`, `scripts/analyze_prereg5.py`, `configs/prereg_v5_plan.yaml`, `tests/test_prereg5.py`)
- Date: 2026-12-04
- Trigger: new module under `src/`; new pre-registration (H14, H15) and new method section (v1.5)
- What changed: before: no analysis of deep supervision against A2. After: `src/prereg5.py` holds the constants (margin 5%, alpha 0.05 / 2, reach 0.8, accuracy tolerance 0.3 points), the six groups and their tuned configs, and `analyze_setting` / `analyze_all`; it reuses `margin_verdict`, `overall_verdict` and `paired_pct_change` from `src/sweep.py` unchanged. No existing code path changed, and the plan runs through the unchanged `run_final.py`.
- Why: D-038.
- Decision recorded: D-038
- Docs updated: [x] PLAN  [x] HYPOTHESES (H14, H15)  [x] METHOD (v1.5)  [ ] FINDINGS  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-038)  [x] notes (`prereg-v5.md`)  [x] CLAUDE.md (test count)  [x] scripts/README.md
- Experiments invalidated or needing rerun: none. `src/` is locked by the tag `prereg-v5`; `verify_regression.py` is not needed (no change to `train.run` or any model).

## DR-035: prereg-v6 built (new `src/prereg6.py`, `scripts/analyze_prereg6.py`, `configs/prereg_v6_plan.yaml`, `tests/test_prereg6.py`)
- Date: 2026-12-04
- Trigger: new module under `src/`; new pre-registration (H16, H17); new method section (v1.6); six new tuning passes (tags t26 to t31) of the existing protocol
- What changed: before: no analysis over several tunings of an arm. After: `src/prereg6.py` holds the constants, the twelve groups and their tuned configs, the tuning-level statistics (`pair_count`, `exact_rank_p`, `hier_bootstrap`) and `analyze_setting` / `analyze_all`; it reuses `margin_verdict`, `overall_verdict` and `paired_pct_change` of `src/sweep.py` unchanged. The sweep code, the tuning protocol (25 trials, 2 selection seeds, 3,000 steps, selection target the dataset's high target) and `run_final.py` are unchanged; the arms `g_base`, `g_deepsup`, `c_base`, `c_deepsup` are tuned under six new tags.
- Why: D-039.
- Decision recorded: D-039
- Docs updated: [x] PLAN  [x] HYPOTHESES (H16, H17)  [x] METHOD (v1.6)  [ ] FINDINGS  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [x] DECISIONS (D-039)  [x] notes (`prereg-v6.md`)  [x] CLAUDE.md (test count)  [x] scripts/README.md
- Experiments invalidated or needing rerun: none. `verify_regression.py` is not needed (no change to `train.run` or any model). The tags t26 to t31 are new; the lock tag `prereg-v6` goes on after the six tuned configs are committed.

## DR-036: `scripts/analyze_prereg6.py` command-line defaults named the prereg-v5 plan and table (fixed after the runs, before any result of prereg-v6 was read)
- Date: 2026-12-06
- Trigger: bug found when the pre-registered analysis was first run on the 240 finished runs: `--plan` defaulted to `configs/prereg_v5_plan.yaml` and `--out` to `results/processed/prereg_v5.csv` (a copy error when the script was derived from `analyze_prereg5.py`; the string replacement did not match `prereg_v5`). The run stopped with "setting G: groups ... are missing"; no result was produced from the wrong plan.
- What changed: before: wrong defaults, no test of them. After: defaults are `configs/prereg_v6_plan.yaml` and `results/processed/prereg_v6.csv`; a test (`test_script_defaults_point_at_the_v6_plan_and_output`) runs `main()` with no arguments and checks them. `scripts/` is not locked by `prereg-v6`; `src/`, the plan, the twelve tuned configs and the hypotheses are unchanged since the tag, and the analysis code in `src/prereg6.py` was not touched. The committed `prereg6_analysis.txt` of the failed run held a traceback; it is replaced by the real output.
- Why: the defaults are what the researcher runs; the analysis functions themselves had passed their tests and were called with the same data, giving the same output as the CLI after the fix (checked: `analyze_setting` and `analyze_all` on the real scores).
- Decision recorded: none needed (a bug fix with no effect on any rule or number)
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (F-042 notes it via E-049)  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [ ] FIGURES  [ ] DECISIONS  [x] EXPERIMENT_LOG (E-049, Valid)  [ ] CLAUDE.md (test count 601)
- Experiments invalidated or needing rerun: none.

## DR-037: Paper draft and LaTeX report brought up to date with the studies since 2026-11-27 (documentation only)
- Date: 2026-12-06
- Trigger: the living draft (v0.3) and the report (single dataset, three studies) were out of date: the selective-backward parts "still read as of 2026-10-25", C-20 and C-24 were `planned`, and the report scope said "one dataset (MNIST)" while Fashion-MNIST, a deep MLP with SGD and two CIFAR-10 settings had been run and (for Fashion-MNIST, CIFAR-10) pre-registered and confirmed.
- What changed: before: paper v0.3 and report v1 describe MNIST only. After: paper v0.4 (abstract, introduction, method, setup, results 5.3 and 5.6 to 5.9, limitations, conclusion; claims C-20, C-24 rewritten, C-38 to C-41 added); report with new chapters 9 (settings) and 10 (deep supervision on CIFAR-10), discussion and conclusion renumbered 11 and 12, abstract, introduction, methods, protocol and appendices updated, new tables and figures generated by `report/scripts/make_tables_settings.py` and `fig_settings.py` from `results/processed/*.csv`. No number was changed; every new number is copied from a finding and carries a claim ID in the paper.
- Why: documents must say what the evidence says (CLAUDE.md: update the paper draft if any evidence changed).
- Decision recorded: D-040
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (unchanged)  [ ] LITERATURE  [ ] RISKS  [x] CLAIMS  [x] PAPER_DRAFT  [x] FIGURES  [x] DECISIONS (D-040)  [x] notes (`cross-setting-summary.md`)  [ ] CLAUDE.md
- Experiments invalidated or needing rerun: none.

## DR-038: Wall-clock study added (exploratory, D-041)
- Trigger: a new experiment not in `docs/PLAN.md` (open item 2); no change to hypotheses, thresholds, baselines, tuning or method.
- What changed: before: C-23 rests on a derived time per step, no measured time to target. After: a measured time to target on MNIST for A1, S30, S20w0, SBT, with the reading rule fixed before the run (D-041).
- Decision recorded: D-041
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (F-043)  [ ] LITERATURE  [x] RISKS (R-22 partly closed)  [x] CLAIMS (C-23 annotated, C-42)  [x] PAPER_DRAFT  [x] DECISIONS (D-041 and its amendment)  [x] EXPERIMENT_LOG (E-050)  [x] CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none.

## DR-039: Wider-CNN exploratory test added (D-042)
- Trigger: a new experiment not in `docs/PLAN.md` (open item 1); no change to hypotheses, thresholds, baselines, tuning or method.
- What changed: before: the explanation that the selective pass fails on CIFAR-10 because the network fits few rows was untested. After: a four-seed exploratory check with a 16-channel CNN that fits 93% of training rows (rules fixed before the runs, D-042); the stronger-accuracy network stays untested.
- Decision recorded: D-042
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (F-044)  [ ] LITERATURE  [ ] RISKS  [x] CLAIMS (C-43)  [x] PAPER_DRAFT  [x] DECISIONS (D-042 and its amendment)  [x] EXPERIMENT_LOG (E-051)  [x] CLAUDE.md (test count)  [x] notes/cross-setting-summary.md (the fit conjecture reworded: checked once, not settled)  [x] notes/setting-cifar-wide.md (design for the rest)
- Experiments invalidated or needing rerun: none.

## DR-040: Novelty wording corrected after the systematic search (D-043)
- Trigger: evidence from the literature contradicted a statement already written into the paper draft, report and findings (that our CIFAR-10 failure agrees with prior work).
- What changed: before: the failure was described as consistent with known weaknesses of loss-based selection. After: it is described as a result not predicted by the clean-CIFAR-10 literature, in a different regime, with the Selective-Backprop percentile rule untested there.
- Decision recorded: D-043
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (F-044)  [x] LITERATURE  [ ] RISKS  [x] CLAIMS (C-39 annotation)  [x] PAPER_DRAFT  [x] DECISIONS (D-043)  [ ] CLAUDE.md
- Experiments invalidated or needing rerun: none.

## DR-041: Two exploratory checks added after the literature search (D-044)
- Trigger: new experiments not in `docs/PLAN.md`; no change to hypotheses, thresholds, baselines, tuning or method.
- What changed: before: the selection rule and noisy rows were untested explanations of the CIFAR-10 failure. After: two four-seed checks with rules written before the runs (D-044).
- Decision recorded: D-044
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (F-045)  [x] LITERATURE  [ ] RISKS  [x] CLAIMS (C-44)  [x] PAPER_DRAFT  [x] DECISIONS (D-044)  [x] EXPERIMENT_LOG (E-052)  [x] CLAUDE.md (test count)
- Experiments invalidated or needing rerun: none.


## DR-042: Related-work wording narrowed after the second search (D-045)
- Date: 2026-12-10
- Trigger: the second logged literature search found MNIST-like precedents that the report did not cite.
- What changed: before: the closest published relative of the MNIST-like results was named as the Kondo gate (Osband 2026). After: Loshchilov & Hutter 2016 and Dong et al. 2021 are cited as earlier loss-based selection on MNIST-like data without FLOPs or compute-matched tuned baselines; the Kondo gate stays the closest in counted backward passes.
- Decision recorded: D-045
- Docs updated: [ ] PLAN  [ ] HYPOTHESES  [ ] METHOD  [ ] FINDINGS  [x] LITERATURE  [ ] RISKS  [ ] CLAIMS  [x] PAPER_DRAFT  [x] DECISIONS (D-045)  [ ] EXPERIMENT_LOG  [ ] CLAUDE
- Experiments invalidated or needing rerun: none.


## DR-043: A direct test of noisy high-loss CIFAR-10 rows added (D-046)
- Date: 2026-12-10
- Trigger: new experiment not in `docs/PLAN.md`; no change to hypotheses, thresholds, baselines, tuning or method.
- What changed: before: "the highest-loss CIFAR-10 rows are noisy or too hard" was an untested explanation. After: a 10-seed per-row loss study with an injected-noise calibration, rules written before the runs (D-046).
- Decision recorded: D-046
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (F-046)  [ ] LITERATURE  [ ] RISKS  [x] CLAIMS (C-45)  [x] PAPER_DRAFT  [x] DECISIONS (D-046)  [x] EXPERIMENT_LOG (E-053)  [x] CLAUDE
- Experiments invalidated or needing rerun: none.


## DR-044: Selective-Backprop gets a model factory for the CIFAR-10 CNN, and the setting tag h2 is added (D-047)
- Date: 2026-12-10
- Trigger: change in `src/` (the model that `run_sb` builds) and a new setting tag; no change to hypotheses, thresholds, baselines or method.
- What changed: before: `run_sb` always built the MLP `MeetNet`; D-044 ran SB on the CNN by replacing the factory from outside. After: `run_sb` builds `ConvNet(arm="base", channels=conv_channels)` when the config says `dataset: cifar10cnn`, and the MLP otherwise; every MLP run is bit-identical (`scripts/verify_regression.py`, a test).
- Decision recorded: D-047
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (F-047)  [ ] LITERATURE  [ ] RISKS  [x] CLAIMS (C-46)  [x] PAPER_DRAFT  [x] DECISIONS (D-047)  [x] EXPERIMENT_LOG (E-054)  [x] CLAUDE
- After the results (2026-12-11): the tuning rule of D-014/D-017 has no stated case for a sweep in which no trial reaches the target (c_sb in t32); the sweep's winner is then an arbitrary pick among near-equal scores. Recorded in D-047 and E-054; no rule changed.
- Experiments invalidated or needing rerun: none (E-052 part 1 used the same model through the outside patch).


## DR-045: Post-hoc group SBT2b (trial 9 of t32) and tag h3 added (D-048)
- Date: 2026-12-11
- Trigger: new post-hoc experiment not in `docs/PLAN.md`, requested by the researcher after the protocol gap of DR-044 was found; no change to hypotheses, thresholds, baselines, tuning protocol or method.
- What changed: before: the beta-2 final group was the preset rule's pick among 25 failing trials. After: one additional, clearly post-hoc group with the best trial by late validation accuracy; SBT2 and its verdict stay.
- Decision recorded: D-048
- Docs updated: [x] PLAN  [ ] HYPOTHESES  [ ] METHOD  [x] FINDINGS (F-048)  [ ] LITERATURE  [ ] RISKS  [x] CLAIMS (C-47)  [x] PAPER_DRAFT  [x] DECISIONS (D-048)  [x] EXPERIMENT_LOG (E-055)  [ ] CLAUDE
- Experiments invalidated or needing rerun: none.
## DR-046: prereg-v7 drafted (D-049); nothing locked, no hypothesis or code changed
- Date: 2026-12-11
- Trigger: a new pre-registration plan was drafted at the researcher's request; the drift protocol is recorded now because the plan proposes hypotheses (H18 to H22), a new tuning rule for the all-trials-fail case and `src/` changes, all of which wait for approval.
- What changed: docs only (`docs/notes/prereg-v7.md`, D-049 proposed). Before and after: the open item "ResNet-class network" had a sketch (`setting-cifar-wide.md` item 5); it now has a full draft plan.
- Decision recorded: D-049 (proposed)
- Docs updated: [x] PLAN  [ ] HYPOTHESES (after approval)  [ ] METHOD  [ ] FINDINGS  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [x] DECISIONS (D-049)  [ ] EXPERIMENT_LOG  [ ] CLAUDE
- Experiments invalidated or needing rerun: none.

## DR-047: prereg-v7 design approved with changes (D-049); H18 to H20, H22, H23 added, H21 withdrawn
- Date: 2026-12-29
- Trigger: a hypothesis added and a proposed one withdrawn, a tuned arm added, test-set evaluation planned.
- What changed: docs and paper only. Before: a draft with deep supervision (H21), no tuned top-30% arm, no test-set claim, about 1,220 runs. After: `docs/notes/prereg-v7.md` section 12, about 940 runs. No code, config or result changed. Nothing is locked.
- Decision recorded: D-049 (accepted)
- Docs updated: [x] PLAN  [x] HYPOTHESES  [ ] METHOD (with the code)  [ ] FINDINGS  [ ] LITERATURE  [ ] RISKS  [ ] CLAIMS  [ ] PAPER_DRAFT  [x] DECISIONS  [ ] EXPERIMENT_LOG (no runs)  [ ] CLAUDE  [x] paper/tmlr
- Experiments invalidated or needing rerun: none.
