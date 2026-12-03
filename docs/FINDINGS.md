# Findings

Curated conclusions, each with evidence, scope, and confidence. A finding is **not** a raw result: raw results go in `EXPERIMENT_LOG.md`, and findings are what we currently believe because of them. Newest at the bottom. Template: `docs/templates/finding-entry.md`.

Rules:
- Every finding cites evidence IDs (`E-...`).
- Status values: `tentative`, `supported`, `refuted`, `superseded by F-0XX`.
- When a finding changes status, check `paper/CLAIMS.md` and the paper draft (drift protocol step 4).
- Include negative and inconclusive findings.

---

## F-001: The FLOP counter matches the analytic count for arm A
- Type: verification (deterministic check; tests no hypothesis)
- Status: supported
- Confidence: high (exact match)
- Evidence: E-001 (logged 155,058,176 FLOPs/step at batch size 128). Analytic count for the 784-256-128-256-10 MLP: forward 2*128*268,800 = 68,812,800; weight gradients 68,812,800; input gradients for layers 2 to 4 only, 2*128*68,096 = 17,432,576 (layer 1 needs none); total 155,058,176.
- Scope: arm A, this architecture, batch size 128, optimizer FLOPs excluded.
- Implications: FLOPs-to-target comparisons across arms can use `src/flops.py`. Satisfies the intent of Stage 1's "FLOP counter verified" exit criterion and Stage 2 test 5.
- Found / last re-verified: 2026-10-21

## F-002: Untuned baseline is reproducible; 0.97 and 0.975 are usable targets, 0.98 is too noisy on a 5,000-sample validation set
- Type: exploratory
- Status: tentative
- Confidence: medium-low (untuned baseline only, 5 seeds)
- Evidence: E-001. Final validation accuracy 0.9769 (sd 0.0022, 5 seeds). Steps to 0.97: 900, 1200, 950, 900, 850 (mean 960, sd 124). Steps to 0.975: 1700, 1750, 1600, 1550, 1400 (mean 1600, sd 123). Steps to 0.98: 4300, 5750, never, 4000, 2200 (4 of 5 seeds). Binomial sampling error of accuracy at 0.975 with n = 5,000 is about 0.22 points, the same size as the seed-to-seed spread.
- Scope: arm A, constant learning rate 1e-3, AdamW, batch 128, ReLU MLP, fixed 55k/5k split.
- Implications: D-003 should use 0.97 and 0.975 (and report 0.98 only as secondary). Consider whether a larger validation split (for example 50k/10k) is worth a new decision superseding part of D-008, because a 0.2-point sampling error limits what differences can be resolved. Re-check after arm A is tuned (D-014).
- Found / last re-verified: 2026-10-21

## F-003: Per-step FLOP overhead of each arm relative to arm A
- Type: verification (deterministic count)
- Status: supported
- Confidence: high (counted, not sampled; independent of batch size because all costs scale linearly with it)
- Evidence: `scripts/flops_overhead.py`, output `results/processed/flops_overhead_v1.1.csv`. Overhead vs arm A: deepsup +0.63%, ae +115.64%, meet +22.91%, meet with sigma_inv +34.57%, meet_ao +44.55%, meet_frozen +11.67%, meet_grad +5.83%.
- Scope: this MLP (784-256-128-256-10, `d_aux` 128), one training step including all extra forwards and backwards, optimizer FLOPs excluded.
- Implications: to win at equal FLOPs, arm D must reduce steps-to-target by more than about 19% (1 - 1/1.2291) just to break even on FLOPs. The autoencoder arm C is costly because it reconstructs the 784-dimensional input. The frozen-G variant V3 is the cheapest meeting-loss variant. This sharpens risk R-02.
- Found / last re-verified: 2026-10-21

## F-004: In short untuned diagnostic runs the meeting loss neither collapses nor helps at equal steps; alignment is positive for D, weaker for V2, and about zero for the frozen G
- Type: exploratory
- Status: tentative
- Confidence: low (one seed per arm, 2,000 steps, untuned loss weights, validation sampling error about 0.2 points)
- Evidence: E-003. No non-finite values and no collapse of `h_var` in any of the three runs. Alignment after warm-up is positive at 100% of evaluations for meet (median 0.50) and meet_ao (median 0.22), and at 33% for meet_frozen (median -0.02). Validation accuracy tracks arm A seed 0 within about 0.4 points (last-five mean: A 0.9755, meet 0.9740, meet_ao 0.9703, meet_frozen 0.9757). `h_var` grows (meet 4.3 to 13.2, meet_ao 4.0 to 58.2, meet_frozen 4.1 to 22.9) and the V2 inverse loss rises from 1.6 to 41.3.
- Scope: MNIST MLP, AdamW, constant learning rate 1e-3, `lam_meet` 0.1, `lam_inv` 1.0, warm-up 500, ReLU, seed 0.
- Implications: the implementation is usable for the sweeps. At equal steps there is no visible gain while the arms cost 12% to 45% more FLOPs per step (F-003), so any gain has to come out of tuning (risk R-02). The frozen G behaves as a near-null control. Not evidence for or against H1 or H3. Recheck V2 over a longer run, because its inverse loss is still rising at step 2000.
- Found / last re-verified: 2026-10-22

## F-005: Control F (`meet_grad`) is nearly inert: its gradient on the middle state is 2*lam_meet*eta_hat/d times the task gradient
- Type: verification (derivation plus measurement; tests no hypothesis)
- Status: supported
- Confidence: high (analytic and measured, agree to five digits)
- Evidence: With `L_meet = mean((h - b)^2)` over B*d elements and `b = sg(h - eta_hat*B*g_h)`, where `g_h` is the gradient of the batch-mean task loss, the gradient of `lam_meet*L_meet` on `h` is `2*lam_meet*eta_hat*g_h/d`, parallel to `g_h` and smaller by that factor. Measured on a random batch with `src/model.py` (d = 128, eta_hat = 0.1): ratio of norms 0.00006 at lam_meet = 0.0382 (the t1 winner), 0.00156 at 1.0, 0.01375 at 8.8, against 0.00006, 0.00156 and 0.01375 predicted. E-004: F's winner scores 1.10 times arm A's under first crossing and 0.99 times under two consecutive evaluations (F-006), which is what arm A plus 5.8% FLOPs overhead (F-003) and tuning noise would give.
- Scope: this implementation, d_mid = 128, eta_hat = 0.1, `lam_meet` anywhere in the D-014 range (at most 1.4% of the task gradient at lam_meet = 8.8).
- Implications: F cannot serve as an upper bound or as an informative reference for gradient alignment (H3) or for H5; report it as a negative control. Because the factor is tiny for any optimizer, the D-013 remark that F is informative under SGD with momentum does not hold at these settings. A meaningful F needs a larger effective step (a rescaled `eta_hat`, or a sum instead of a mean in `L_meet`); that changes the method, so it needs its own decision before the SGD experiments (R-19).
- Found / last re-verified: 2026-10-22

## F-006: Rankings among the top arms depend on the crossing rule; the meeting loss (D) is behind A under all three rules in the t1 selection sweep
- Type: exploratory
- Status: tentative
- Confidence: low (selection seeds 1000 and 1001 only, 25 trials per arm, 3,000 steps, 5,000-sample validation set)
- Evidence: E-004 re-scored with `scripts/rescore_sensitivity.py` (`results/processed/sensitivity_t1.csv`). Ratio of an arm's winning score to arm A's, in-sample / held-out (best trial picked on one seed, scored on the other seed, averaged over both directions), under first crossing, two consecutive (adopted, D-018) and a 3-evaluation mean:
  D meet 1.31 / 1.17, 1.19 / 1.29, 1.25 / 1.25. B deepsup 1.03 / 0.82, 0.82 / 0.77, 0.89 / 0.79. F meet_grad 1.10 / 1.08, 0.99 / 1.01, 1.06 / 0.98. E base_lowlr 1.38 / 1.22, 1.18 / 1.88, 1.25 / 1.61. C ae 2.07 / 1.87, 1.80 / 1.99, 1.90 / 2.03.
  Arm A's own score is 186 GFLOPs in-sample under first crossing and 233 under two consecutive; its held-out score is 233 and 248, so in-sample scores are optimistic by 7% to 25%. 118 of 182 crossings were single-evaluation flukes (D-018).
- Scope: this sweep only; selection results, not confirmatory evidence (D-015).
- Implications: D is behind A by 17% to 31% on every rule and view, and its best trials use a small `lam_meet` (E-004), so there is no sign of a gain at these settings. B is ahead of A by 11% to 23% under the two smoothed rules, and by 18% held-out but only level in-sample (1.03) under first crossing, and tuning noise of this size is not yet measured, so the B-versus-A difference is not a result until the re-tuning noise floor (tag t2) says how far arm A's own score moves between two tunings (D-014, R-17). E's held-out score is unstable (1.22 to 1.88), which confirms that E needs a better tuning protocol before H5 (to be decided).
- Found / last re-verified: 2026-10-22
- Update (2026-10-22, E-005, F-007): the re-tuning pass t2 shows no shift in arm A's winning score (0.0% under the adopted rule), so the B-versus-A difference above exceeds the selection-level noise floor; it is still to be confirmed with final seeds.

## F-007: Re-tuning arm A with independent seeds reproduces its selection score; deep supervision (B) is ahead of both tunings at the selection level
- Type: exploratory
- Status: tentative
- Confidence: low to medium (selection seeds only; one pair of tunings of A; 25 trials per arm; scores on a 50-step grid)
- Evidence: E-005 and E-004 under the adopted rule (D-018). Arm A: both tunings score 232.6 GFLOPs (mean 1500 steps) although their winning hyperparameters differ widely; the top six trials of each tuning lie between 232.6 and 263.6. Arm B: the winner t10 scores 191.2 (steps 1200 and 1250), the runner-up 218.5, the third 245.8. B's t10 is also the best trial when picked on either seed alone (held-out score 191.2, ratio 0.77 to A's held-out 248.1). A's winners have a larger seed spread (steps 1250 and 1750; 1600 and 1400).
- Scope: MNIST MLP, selection seeds 1000, 1001, 2000, 2001, 3,000-step runs.
- Implications: the tuned baseline is stable at the selection level, which lowers the worry that arm A is a weak or lucky baseline (R-17), though the final-seed noise floor of D-014 is still to be measured. B ahead of A by about 18% (6% for its runner-up) is a lead worth testing with final seeds; it is not a result. If it holds, B is the arm that D has to beat for H2, and D (1.19 times A) has a larger gap to close.
- Found / last re-verified: 2026-10-22

## F-008: At the selection level no meeting-loss variant beats tuned arm A on FLOPs; alignment is high for D yet its best trials use a small weight, and the frozen-G variant that ties A has about zero alignment
- Type: exploratory
- Status: tentative
- Confidence: low to medium (selection seeds only, 25 trials per arm, 3,000 steps, 5,000-sample validation set)
- Evidence: E-004, E-005 and E-006 under the adopted rule (D-018). Ratio of the winning score to arm A's 232.6 GFLOPs (in-sample / held-out): D 1.19 / 1.29, V1 1.44 / 1.41, V2 1.28 / 1.20, V3 0.97 / 0.91. Mean steps: A 1500, D 1450, V2 1325, V3 1300, V1 1600. Alignment of the winners after step 1000: D +0.75, V1 +0.81, V2 +0.20, V3 -0.003 (median). D: 1 of 6 trials with `lam_meet` above 0.5 reached 0.975, against 11 of 19 at 0.5 or below; D's winner has `lam_meet` 0.0051.
- Scope: MNIST MLP, AdamW, relu or tanh, selection seeds 1000 and 1001 (A also 2000 and 2001), 3,000-step runs.
- Implications: the expected outcome of the Stage 3 test of H1 is a null or negative result, and H1 can only be settled by the confirmatory runs. The ranking among A, B-code, F and V3 (within 4%) is inside the tuning noise (the top six trials of A span 12%). That D's alignment is high while the tuned weight is small is consistent with, but does not show, the idea that a target aligned with the true gradient adds little next to backpropagation (METHOD: an exact-gradient component only rescales the gradient); testing that is a Stage 4 question. Do not read V3's tie as a meeting effect (its alignment is zero). If H1 fails in Stage 3, the gate in GUIDE Section 6 applies.
- Found / last re-verified: 2026-10-22

## F-009: The meeting loss (arm D) needs about 36% more FLOPs than tuned arm A to reach 97.0% and 97.5% validation accuracy; H1 is refuted, while gradient alignment is high (H3)
- Type: confirmatory
- Status: supported (as a null result: the pre-registered outcome of H1 is "refuted")
- Confidence: high within its scope (20 paired seeds, two targets, intervals far from both zero and a 15% gain)
- Evidence: E-008. D against A: +36.9% [+26.4, +47.4] at 0.97 and +35.5% [+26.9, +44.4] at 0.975 (97.5% paired bootstrap intervals), mean steps 1025 and 1510 against 920 and 1370. Against the second tuning of A: +2.2% [-4.7, +9.9] and +15.6% [+9.5, +22.5]. Alignment of D with the task gradient: +0.75 to +0.79 in every run, positive at 100% of evaluations (H3 threshold met).
- Scope: MNIST, 784-256-128-256-10 MLP split at the 128-d middle layer, AdamW, 25-trial random-search tuning per arm (D-014, D-017, D-018), 3,000 steps, 55,000 / 5,000 split, one tuned configuration per arm.
- Implications: the paper's main result is a null (negative) result on this setting; H2 and H5 are not tested (gated). That alignment is high while the gain is absent supports the view that a target aligned with the true gradient adds little next to backpropagation, but this is an interpretation, not a tested mechanism; testing it is a Stage 4 question. The Stage 3 gate row "no gain or worse" applies (GUIDE Section 6). It does not say anything about SGD, other tasks or other layers (H4 is untested), and control F (negative control) cannot address the exact-gradient question (F-005).
- Found / last re-verified: 2026-10-23

## F-010: Deep supervision (arm B) does not beat tuned arm A at the primary targets; the selection-level lead of 18% did not replicate (H6 refuted)
- Type: confirmatory (the hypothesis was generated from the exploratory finding F-007 and pre-registered in D-019 before any final seed)
- Status: supported (as a null result: the pre-registered outcome of H6 is "refuted")
- Confidence: medium to high for the comparison with A; the comparison with A2 gives another answer, see F-011
- Evidence: E-008. B against A: +2.3% [-4.8, +10.4] at 0.97 and +1.7% [-5.0, +9.2] at 0.975. Exploratory: against A2, -23.7% [-27.8, -19.1] and -13.2% [-18.7, -7.2]; at 0.98 against A -19.2% [-28.0, -9.0] and against A2 -14.1% [-21.7, -6.9], with B missing 0.98 in 1 of 20 seeds against 8 for A and 3 for A2.
- Scope: as F-009.
- Implications: the pre-registered conclusion is that B is not more efficient than A at 0.97 or 0.975. B being ahead of A2 and, at 0.98, ahead of both is a lead for a later confirmatory run (planned in advance on fresh seeds, D-015), not a claim. Selection on 2 seeds overstated B's advantage (191.2 at selection, 216.1 on 20 seeds).
- Found / last re-verified: 2026-10-23

## F-011: Two tunings of arm A tie at selection but differ by 17% to 34% on the final seeds; selection-level differences from 2 seeds are not reliable at this size
- Type: exploratory
- Status: tentative
- Confidence: medium (one pair of tunings, 20 seeds each)
- Evidence: E-008. A2 against A: +34.0% [+26.5, +42.0] at 0.97, +17.2% [+6.7, +27.7] at 0.975, -6.0% [-13.8, +2.1] at 0.98. Mean GFLOPs to 0.975, selection to final: A 232.6 to 212.4, A2 232.6 to 248.9, B 191.2 to 216.1, D 276.3 to 287.8. The across-seed SD of log steps-to-0.975 on the final runs is only 0.08 to 0.12.
- Scope: MNIST MLP, arm A, 25 trials per tuning, 2 selection seeds, target 0.975.
- Implications: the dominant noise is in the tuned configuration (2-seed selection among 25 trials, with the minimum of a noisy score chosen), not in the training seed; F-007's 0.0% re-tuning shift was a selection-level tie that did not carry over. The D-019 rule uses the shift only to block a "supported" verdict, so it did not matter for the two "refuted" verdicts. H1 holds against either tuning of A; H6 does not (F-010). Any future comparison should pre-register which baseline is the reference, and either select with more seeds or re-evaluate the top few trials on fresh seeds before choosing. Statements about arms must say they are conditional on the tuned configurations (R-21).
- Found / last re-verified: 2026-10-23

## F-012: A selective backward pass (backward only for the highest-loss 30% of each batch) reached 97.0% and 97.5% at about 0.61 to 0.63 of tuned arm A's FLOPs in a 3-seed pilot; random rows of the same size did worse than A
- Type: exploratory
- Status: tentative
- Confidence: low to medium (3 seeds, one tuning of A, FLOPs not wall-clock)
- Evidence: E-010 (pilot GO under the rule written before the run); E-009 (gradient concentration). S30 / S50 / R30 mean FLOPs ratio vs A: 0.634 / 0.768 / 1.413 at 0.97 and 0.612 / 0.707 / 1.181 at 0.975; no missed seeds; every individual seed of S30 and S50 is below the 0.85 GO line at both targets (highest: S50 seed 601 at 0.975, 0.809).
- Scope: MNIST MLP, hyperparameters inherited from `t1_base_two.yaml`, 3,000 steps, seeds 600 to 602, sel_warmup 100, FLOPs counted for the forward pass of the full batch plus the backward pass of the selected rows (optimizer and top-k ignored).
- Implications: a lead for a pre-registered test, not a claim (D-015). Most of the saving follows from the per-step cost, so the question for a confirmatory test is whether the step count stays near A's across seeds, tunings and a second setting. R30 shows that the selection by loss is what keeps the step count low.
- Found / last re-verified: 2026-10-25

## F-013: The meeting gradient is mostly parallel to the task gradient and lives on the same high-loss rows that selective backward keeps; at the tuned weight it is a small addition (checks A and L)
- Type: exploratory
- Status: tentative
- Confidence: low to medium (3 seeds, arm D at one tuned configuration, first-order local measurements, one weak probe)
- Evidence: E-012. Lower-layer cosine of the meeting and task gradients 0.75 to 0.80 at steps 500 to 2000; 57% to 64% of the meeting gradient's squared norm is parallel to the task gradient; its norm is 16% to 21% of the task gradient's before the weight 0.005. The meeting gradient has 97% to 99% of its norm in the top 30% of rows by loss (the task gradient: 97% to 99%, arm A 98% to 99.7%), with correlation 0.993 between a row's loss and the norm of its meeting direction. In h-space the meeting direction is closer to backprop's (cosine 0.60 to 0.68) than to the perfect-local-inverse direction (0.25 to 0.31), and backprop and that direction differ (0.37 to 0.44). Pre-registered verdicts: Q1 NOT REDUNDANT, Q2 NO, Q3 GN DIFFERS, L ALREADY SELECTIVE.
- Scope: MNIST MLP, arm D at `t1_meet_two` (tanh, `lam_meet` 0.005), AdamW, seeds 600 to 602, 3,000 steps, 16 fixed training batches of 128 per checkpoint.
- Implications: consistent with the reading that the meeting signal adds little to backpropagation in this setup (same rows, mostly the same direction, small weight), not a test of it; G0 and B decide it. The Q1 verdict rests on a one-step probe that overshoots late in training (the task step raises the loss in 5 of 6 seed-steps at 1000 and 2000), so it should not be quoted as evidence that the orthogonal part carries information. The learned G does not approximate the curvature direction, while the curvature direction itself differs from backprop's, which keeps check B's oracle arms open as a different signal. The hybrid arm (meeting loss on the selected rows) is not added to `prereg-v2` (rule of check L). Any paper statement needs the scope above (C-15, C-16).
- Found / last re-verified: 2026-10-25

## F-014: At arm A's tuned settings, adding the learned meeting signal with its strength set relative to the task gradient slows training at every tested dose, and the larger doses blow up the middle representation (check G0)
- Type: exploratory
- Status: tentative
- Confidence: medium for "harms at rho 0.1 and above" (10 paired seeds, intervals far from 0, paired design removes tuning noise); low for any statement about doses below 0.1 or about the cause
- Evidence: E-013. Steps-to-target versus rho = 0: +76% / +60% (rho 0.1), +186% / +114% (0.3), +208% / +114% (1 and 3) at 0.97 / 0.975, all intervals above +40%; verdict DOSE HARMS by the rule fixed in advance. Median `h_var` after step 1000 is 7 at rho 0 and 1.2e3 to 1.3e5 at the tested doses, with the inverse loss following it; final validation accuracy falls from 0.980 to 0.976 (0.1), 0.955 (0.3), 0.78 and 0.83 (1 and 3).
- Scope: MNIST MLP, arm A's tuned settings (relu, AdamW, cosine, batch 128, 3,000 steps), learned `G` as in arm D with its tuned `lam_inv`, rho in {0, 0.1, 0.3, 1, 3}, seeds 1100 to 1109, with the ramp of 200 steps. The smallest dose is about 100 times arm D's effective dose (F-013), so this says nothing about doses near arm D's.
- Implications: the E-008 null for arm D is not a case of "a too weak signal that more strength would rescue": more strength made it clearly worse here. It does not show that the signal is harmful at arm D's own dose. A low-dose extension or an oracle target with bounded scale (check B) is needed before saying anything about the small-dose regime or about target quality. Feeds claim C-17.
- Found / last re-verified: 2026-10-26 (recomputed from the raw logs on a fresh clone at ba5e89d)

## F-015: With the same fixed hyperparameters, no dose of the learned meeting signal speeds up training in either activation; relu makes the harm grow with the dose, tanh keeps it flat up to rho 1 and breaks at rho 3 (checks G0, G1, G2)
- Type: exploratory
- Status: tentative
- Confidence: medium for "no dose helped by 10% or more" (three checks, 150 paired runs, intervals about +-7% wide at 10 seeds); low for the mechanism of the instability
- Evidence: E-013 (relu, rho 0.1 to 3: +60% to +208% steps), E-015 (relu, rho 0.001 to 0.03: -1% to +9%, harm appearing at 0.03), E-014 (tanh, rho 0.1 to 1: -4% to +6%, intervals include 0; rho 3: +79% to +130%). In tanh the meeting gradient is strongly aligned with the task gradient (+0.8) and the scale of `h` stays at its baseline up to rho 1; in relu `h_var` grows with the dose from the lowest dose on (2.6 times at rho 0.001, 10^2 to 10^4 times at rho 0.3 to 3).
- Scope: MNIST MLP, arm A's tuned `lr`, `wd`, schedule and batch size (not retuned for tanh), learned `G` with arm D's `lam_inv`, 3,000 steps, ramp of 200 steps, one meeting-loss form (linear in `h`, strength relative to the task gradient at `h`), seeds 1100 to 1129 in three blocks.
- Implications: (1) Giving the signal more strength does not rescue the idea in this setup: the E-008 result is not a too-weak-signal artifact. (2) The signal is not wrong in direction (alignment +0.8 in tanh); it is redundant with backpropagation at these settings, which is what F-013 suggested from geometry alone. (3) The one clear design lesson: a meeting term that is linear in `h` with the strength tied to the task gradient is unstable when the activation does not saturate; a method that uses such a signal needs a bound or a normalisation of the middle state's scale. (4) The additive use of the signal is exhausted by these checks; what remains open is whether the signal can replace part of backpropagation at a lower cost (check D), and whether a better target changes the picture (check B). The Gate 3 condition of `mechanism-overview.md` is not met. **Correction to F-014's reasoning:** F-014's implication that an unbounded `h` is the cause stands as a hypothesis; the claim in the G1/G2 plan that tanh "bounds `h`" was wrong (see E-014).
- Found / last re-verified: 2026-10-26 (recomputed from the raw logs on a fresh clone at 5fee443)

## F-016: On this CPU the selective backward arm saves much less wall-clock time per step than FLOPs: 17.5% at one thread and 8.6% at eight, against 38.7%
- Type: exploratory
- Status: tentative
- Confidence: low to medium (three repeats; the one-thread verdict is within the noise of its 0.85 threshold, per-repeat ratios 0.61 to 0.92)
- Evidence: E-016 (time per step S30 over A: 0.825 at one thread, 0.914 at eight; exact FLOPs ratio 0.613)
- Scope: one CPU (WSL2), MNIST MLP at batch 128, A's tuned hyperparameters, a hand-written backward on the plain MLP; no GPU, no wider model, data loading not timed.
- Implications: (1) The FLOPs saving overstates the speed saving at this model size: top-k selection, the row gather and per-step Python overhead are not in FLOPs. (2) Combined with the step ratios of E-017 and E-018 (about 0.98 to 1.20), a derived and unmeasured estimate puts the time to target at about 0.8 to 1.0 of A's at one thread and 0.9 to 1.1 at eight, so a wall-clock gain is not established. (3) Any wall-clock statement in the paper must come from a measurement of time to target and cover more than one thread setting and, ideally, a larger width or a GPU.
- Found / last re-verified: 2026-10-26 (recomputed from `results/processed/timing_sw1.csv`)

## F-017: A plain smaller batch does not clearly beat batch 128, and against the best small batch the margin of selective backward shrinks to 12% at 0.97 and 29% at 0.975 (3 seeds)
- Type: exploratory
- Status: tentative
- Confidence: low (3 evaluation seeds; the 0.97 value of the best small batch rests on one seed; the small-batch arms had a lighter tuning than arm A)
- Evidence: E-017 (verdict PARTIAL; b48 0.889 and 0.921 of A's FLOPs, S30 0.778 and 0.652, S30 over b48 0.876 and 0.708; per-seed values in the entry); E-018 and E-010 for S30's advantage over A on other seeds
- Scope: MNIST MLP, learning rate tuned only (8 trials, 2 seeds) for batch 32, 48 and 64 with arm A's other settings, horizons of equal samples, S30 with A's hyperparameters, one CPU's worth of FLOP counting (exact).
- Implications: (1) The baseline-in-batch-size question is not settled: it is neither a clear problem nor clearly fine. By the rule the best small-batch arm joins the reference set of `prereg-v2`. (2) The earlier statement in the prep note that the expected effect is far from a 15% margin holds against arm A (ratios 0.65 to 0.78 here) but **not against the best small batch at 0.97** (0.876, one seed at parity); a 15% margin against the best of all references would be at risk of an inconclusive outcome. (3) S30's advantage over A at 0.97 varies by seed group (0.78 here, 0.65 in E-018, about 0.6 in E-010), so the 0.97 target is the noisier of the two. (4) Options for `prereg-v2`, for the researcher to decide: keep 15% against the best of all references and accept the risk; judge the primary comparison against A1 and report the best small batch as a secondary reference; tune the small-batch arms as fully as A before the test (which makes the reference harder); or lower the margin (a decision with a cost for the claim). None is chosen here.
- Found / last re-verified: 2026-10-26 (recomputed from the raw logs on a fresh clone at c4d101b)

## F-018: The FLOPs-to-target of selective backward is flat across the kept fraction 0.1 to 0.3 (0.58 to 0.63 of A at 0.975) and worse at 0.5; the knee rule lands on the lowest tested value
- Type: exploratory
- Status: tentative
- Confidence: low to medium (3 seeds; S10's step penalty at 0.97 is large and seed-dependent)
- Evidence: E-018 (ratios 0.693 / 0.584, 0.629 / 0.582, 0.646 / 0.626, 0.796 / 0.733 for sel_frac 0.1, 0.2, 0.3, 0.5; steps ratios 1.27 to 0.98 at 0.97); exact per-step cost 0.500, 0.557, 0.613, 0.722
- Scope: MNIST MLP, arm A's tuned hyperparameters, `sel_warmup` 100, top-loss rows, 3,000 steps, seeds 1210 to 1212.
- Implications: (1) Keeping fewer rows than 30% gives no clear extra saving: the smaller per-step cost is offset by more steps. (2) The knee rule's answer (0.1) is the edge of the grid; the position of the real optimum is open, and 0.2 looks at least as good as 0.1 on these seeds. (3) The forward pass is 44.4% of A's step, so the achievable per-step saving is bounded at about 56%; the measured best at 0.975 (0.58) is already close to what the per-step bound allows once the extra steps are paid.
- Found / last re-verified: 2026-10-26 (recomputed from the raw logs on a fresh clone at c4d101b)

## F-019: Backpropagating only through the 30% highest-loss rows needed 35% (0.97) and 38% (0.975) fewer FLOPs than tuned A1, and 30% and 36% fewer than a fully tuned batch-48 arm, on 20 paired seeds (H7a and H7b supported)
- Type: confirmatory (the hypotheses were generated from the exploratory findings F-012, F-017 and F-018 and pre-registered in `prereg-v2` before any final seed)
- Status: supported
- Confidence: high for the comparison inside its scope (20 of 20 seeds in the same direction at both targets, intervals far from the 15% margin, small shift, verdicts unchanged by the interval convention and by an independent recomputation); medium for any wider statement
- Evidence: E-022 (S30 against A1 -35.1% [-38.6, -31.5] and -38.4% [-41.2, -35.6], shift 5.5% and 3.9%; S30 against B48 -30.2% [-35.7, -24.3] and -35.5% [-39.8, -30.9]; random control R30 +26.2% and +14.4% against A1); E-019 to E-021 (selection runs)
- Scope: MNIST MLP (D-008), 3,000 steps (B48 8,000), S with `sel_frac` 0.3, `sel_mode` top, `sel_warmup` 100 and the hyperparameters of A1, seeds 1300 to 1319, FLOPs as counted by `src/flops.py` (full-batch forward plus the backward pass of the rows kept; the selection and the gather are not counted); one CPU for the timing evidence
- Implications: the first confirmatory positive result of the project and the claim C-21 and C-27 can carry, worded as in `paper/CLAIMS.md`. It is a controlled, compute-matched confirmation of a known method (Selective-Backprop, Jiang et al. 2019; online hard example mining), with the baseline's tuning noise and a batch-size control built in; it is not a new method. The saving in FLOPs is larger than the saving in time on this CPU (F-016); generality beyond this setting is open (C-24). A plain smaller batch does not clearly beat batch 128 either (B48 against A1: -7.0% [-13.7, +0.2] and -4.6% [-11.9, +3.6]), which agrees with F-017.
- Found / last re-verified: 2026-10-27

## F-020: Keeping 20% of the rows instead of 30% saved a further 7% to 8% of the FLOPs at 0.97 and 0.975 with the same number of steps; no early step penalty is visible (exploratory contrast on the `prereg-v2` logs)
- Type: exploratory (post hoc on the seeds of the confirmatory test; the contrast was not pre-registered; the reading rule was fixed before the run)
- Status: tentative
- Confidence: low to medium (20 paired seeds but the same seeds as H7a and H7b; the interval at 0.975 reaches -1.1%; one MLP, A1's hyperparameters)
- Evidence: E-023. S20 against S30: -7.9% [-12.6, -3.4] at 0.97 and -7.2% [-12.6, -1.1] at 0.975 in FLOPs; steps -0.3% [-5.7, +5.1] and +1.1% [-5.1, +8.1]; per-step cost 86.33 M against 95.09 M FLOPs; equal-step accuracy differences within -0.11 and +0.06 percentage points.
- Scope: MNIST MLP, kept fractions 0.2 and 0.3, `sel_mode` top, warm-up 100, A1's hyperparameters, seeds 1300 to 1319, FLOPs only.
- Implications: the kept fraction is a small lever (about 7% to 8% between 0.3 and 0.2), and the evidence favours a lower constant fraction over a schedule that starts high; the lowest fraction without a step penalty is unknown (F-018: S10 pays about 27% more steps at 0.97 on 3 seeds). The warm-up costs 11% to 12% of the FLOPs to 0.975 and has never been varied. This is a lead for a planned exploratory sweep, not a claim, and not a statement about Selective-Backprop.
- Found / last re-verified: 2026-10-27

## F-021: Selective-Backprop as released needed 44% to 84% more FLOPs than S30 and about as many as tuned A1 to reach 0.97 and 0.975, although it needed a third fewer updates (exploratory, 10 seeds)
- Type: exploratory (pre-fixed plan; reading rule R4; same seeds across groups)
- Status: tentative
- Confidence: low to medium (10 paired seeds, intervals far from zero for the comparison with S30; hyperparameters inherited from A1; one MLP)
- Evidence: E-024. Against S30 (FLOPs, 0.97 / 0.975): SB2 +44.4% [+31.6, +59.0] / +83.7% [+51.9, +120.3]; with the cached count +29.9% / +57.6%; SB2p100 +66.0% / +81.9%; SB3 +36.9% / +55.5%. Against A1: SB2 -7.1% / +18.8%, SB3 -11.9% / +0.6% (cached SB3 -19.0% / -10.6%). Updates to 0.975: 970, 775 and 790 against 1,425 for A1; cost per update of SB2 over the run 2.26 times A1's (1.88 cached; SB3 needs about 3.9 forward batches per update and costs more per update), matching the 2.33 / 1.89 predicted in `docs/notes/improve-reference-arms.md`.
- Scope: MNIST MLP, A1's hyperparameters, beta 2 and 3, history 1,024, one-epoch or 100-step priming, seeds 2100 to 2109, FLOPs as counted by `src/flops.py` with every selection forward pass and the second forward pass charged; no wall-clock claim
- Implications: in our FLOP accounting S's advantage over Selective-Backprop comes from skipping extra selection passes: S keeps the top rows of a batch it already ran forward, Selective-Backprop pays about two forward batches more per update. This is a lead for a pre-registered comparison (with a tuned Selective-Backprop, since it may prefer other hyperparameters), not a claim, and not a statement about GPUs or deep image models where the paper measures time.
- Found / last re-verified: 2026-10-28

## F-022: Constant kept fractions of 0.1 to 0.2 were 6% to 13% cheaper than 0.3, selecting from the first update was the cheapest of 14 arms, and both schedules were worse than a constant fraction (exploratory, 10 seeds)
- Type: exploratory (pre-fixed plan; rules R1, R2, R3, R5; the per-seed counts and curves are extra looks)
- Status: tentative
- Confidence: low to medium for the fraction result (it agrees with E-023); low for the warm-up result (best of 14 arms, not graded in the warm-up length, mechanism unknown)
- Evidence: E-024. FLOPs against S30 (0.97 / 0.975): S25 -7.4% / -2.2%, S20 -6.0% / -10.9%, S15 -9.6% [-15.5, -3.0] / -12.9% [-17.2, -8.9], S10 -6.0% / -13.4%, with a step penalty at 0.1. S20 without warm-up: -22.7% [-27.3, -18.0] / -23.9% [-30.8, -16.3] against S30 and -50.3% / -50.8% against A1, cheaper than S20 in 10 of 10 seeds, 1,260 steps to 0.975 against 1,395; warm-up 25 and 50 not clearly different from 100. Ordered-SGD rule (SOSGD) +12.7% / +2.7% against S30; rising fraction (Sup) +6.8% / +9.3% against S15; gradient-norm ranking -1.9% / +2.0% against S20 (unclear).
- Scope: MNIST MLP, A1's hyperparameters, `sel_mode` top, seeds 2100 to 2109, FLOPs only
- Implications: leads for look 2 and for `prereg-v3`, not claims: a constant fraction between 0.1 and 0.2 and selection from the first update. The high-then-low schedule of Ordered SGD and the rising schedule of Loshchilov and Hutter are not supported under FLOPs here. The warm-up effect must be replicated on new seeds and decomposed (a finer warm-up, the gradient scale) before it is explained.
- Found / last re-verified: 2026-10-28
- Update 2026-10-29: the S20w0 and S15 leads of this finding were replicated on new seeds in look 2 (E-025, F-023); the warm-up mechanism items are taken up in F-024. The status and the numbers above stand as written.

## F-023: The two leads of the headroom study replicated on new seeds: dropping the warm-up saved 12% to 14% of the FLOPs against S20 and a kept fraction of 0.15 saved 10% to 12% against S30; the two do not add (exploratory, 10 seeds)
- Type: exploratory (pre-fixed plan; rules R1, R2, R5, R6; the per-seed counts, the split of the gap and the early-accuracy numbers are extra looks)
- Status: tentative
- Confidence: medium for the replication of both leads (two independent sets of 10 seeds, same direction at both targets, intervals below 0 in the pre-fixed test); low for the size of the no-warm-up effect (it shrank by about a fifth from look 1, the 0.975 interval reaches -1.1%, and about half of it is arithmetic, see Implications)
- Evidence: E-025. S20w0 against S20 (FLOPs, 0.97 / 0.975): -13.8% [-23.3, -3.6] / -12.0% [-22.5, -1.1] (look 1: -17.8% / -14.6%), cheaper in 9 / 8 of 10 seeds, steps -6.5% [-17.0, +5.2] / -6.7% [-18.0, +5.2]; S15 against S30: -12.2% [-17.1, -7.2] / -10.1% [-16.3, -1.3] (look 1: -9.6% / -12.9%); S20w0 against S30: -22.4% [-30.3, -15.7] / -19.7% [-30.2, -6.5] and against A1 -47.1% / -51.0%. Combinations against S20w0: S15w0 -5.8% [-14.5, +3.6] / +5.7% [-4.0, +16.3]; S10w0 +11.5% [+2.8, +20.5] / +7.9% [-5.7, +23.4] with +24.1% / +20.1% steps (rule R2: NO GAIN for both). S30 against A1 again -31.8% / -39.0%.
- Scope: MNIST MLP, A1's hyperparameters for every arm, `sel_mode` top, seeds 2110 to 2119, FLOPs only (S30's time per step was 0.83 of A's at one thread against 0.61 of its FLOPs, F-016; no time analysed here)
- Implications: (1) A constant kept fraction of about 0.15 to 0.2 and selection with a short or no full-backward warm-up are the two leads that can go into a pre-registered plan (rule R6: S20w0 and S15); S15 and S20 differ by only 2.4% and 1.4% in mean FLOPs here and were not separated in look 1 either. (2) Of the 12.05 and 14.64 GFLOPs that S20w0 saves against S20 at 0.97 and 0.975, 6.87 GFLOPs (57% and 47%) is the cost of 100 full steps against 100 selective steps; the rest is 60 and 90 fewer steps, which cannot be told from zero. So the part of the no-warm-up effect that needs a learning explanation is smaller than the headline, and a margin for a confirmatory test should not be set on the headline. (3) The leads are not additive: below a kept fraction of 0.2 without a warm-up there is no gain (S15w0) or a loss with a step penalty (S10w0), and early accuracy falls with the kept fraction when there is no warm-up (0.787, 0.734, 0.649 at update 50 for kept 0.2, 0.15, 0.1, against 0.881 with a warm-up); the plan's rule against combining components without a reason (ledger, section D) therefore stands, and no combination goes forward. (4) Not a claim: a lead for `prereg-v3`, still against untuned Selective-Backprop and with no wall-clock evidence.
- Found / last re-verified: 2026-10-29 (recomputed from the raw logs on a fresh clone at ee725cd; `look2_analysis.py` reproduces the committed table exactly)

## F-024: The no-warm-up effect is not graded in the warm-up length (0, 5 and 10 steps alike, 25 steps not) and rescaling the kept rows' gradient had no effect by the pre-fixed rule; neither the AdamW-state nor the step-at-zero explanation is supported (exploratory, 10 seeds)
- Type: exploratory (pre-fixed predictions and rules R3 and R4; the interval details and the split of the gap are extra looks)
- Status: tentative
- Confidence: low (10 seeds per group; a cliff between 10 and 25 steps cannot be placed or tested at this size; the scale test has intervals of about +-10% and its point changes lean in one direction)
- Evidence: E-025. Against S20 (FLOPs, 0.97 / 0.975): w0 -13.8% / -12.0%, w5 -13.4% [-21.1, -5.9] / -7.1% [-14.4, +2.2], w10 -14.0% [-21.4, -5.9] / -10.4% [-18.3, -2.2], w25 -3.9% [-8.8, +3.1] / -4.9% [-11.3, +1.1] (look 1: w25 -4.7% / -2.4%); rule R3: MIXED. Gradient scale `sel_scale: k`: S20k against S20 -5.4% [-13.1, +1.1] / -9.2% [-15.6, -3.2], S20w0k against S20w0 -3.4% [-12.5, +6.5] / +2.8% [-7.4, +17.3]; rule R4: NO CLEAR EFFECT in both, reading SCALE DOES NOT MATTER. Gaps to S20 at 0.97 against the saved warm-up FLOPs alone: w5 11.71 against 6.53 GFLOPs, w10 12.23 against 6.19, w25 3.43 against 5.15.
- Scope: MNIST MLP with AdamW, A1's hyperparameters, kept fraction 0.2, seeds 2110 to 2119, FLOPs only
- Implications: (1) The optimizer-state explanation (an inflated second-moment estimate after full-size warm-up gradients) predicted a graded dose and a gain from the rescaled gradient; the dose is not graded and the scale test did not pass its bar, although the point changes of S20k lean in the predicted direction (-5.4% / -9.2%) and a scale effect of up to about 10% is not excluded. The step-at-zero explanation predicted no effect at 5, 10 and 25 steps; w5 and w10 show effects, so it fails too. (2) What the numbers allow as a description, not an explanation: very short warm-ups (0 to 10 steps) cost less than 100 and reach the target no later, 25 steps is no better than 100 in this sample, and about half of the gain at w0 is the saved warm-up FLOPs. (3) The mechanism is open and is not worth more runs before the lead itself is tested on fresh seeds; a pre-registered plan can include warm-up 0 and 10 as arms without a mechanism. (4) Both candidate explanations (the AdamW state of E-024's interpretation (4), and a step at zero) are recorded as not supported by the pre-fixed rules, not as refuted.
- Found / last re-verified: 2026-10-29 (recomputed from the raw logs on a fresh clone at ee725cd)

## F-025: Selecting the 20% highest-loss rows from the first update needed 48.5% (0.97) and 48.8% (0.975) fewer FLOPs than tuned A1, 22% and 19% fewer than S30, and 47% and 54% fewer than tuned Selective-Backprop, on 20 paired seeds (H8, H9, H10 supported)
- Type: confirmatory (the hypotheses were generated from the exploratory findings F-021 to F-024 and pre-registered in `prereg-v3` before any final seed)
- Status: supported
- Confidence: high for the three comparisons inside their scope (A1: 20 of 20 seeds, S30: 19 and 18 of 20, SBT: 20 of 20; intervals far from the margins; small re-tuning shift; verdicts unchanged by the interval convention and by an independent recomputation that gave identical numbers); medium for any wider statement; nothing is known about wall-clock time
- Evidence: E-027 (S20w0 against A1 -48.5% [-52.1, -44.2] and -48.8% [-53.4, -43.8], shift 2.1% and 4.0%; against S30 -22.2% [-29.1, -14.7] and -19.1% [-26.1, -11.7]; against SBT, uncached -46.5% [-52.3, -40.3] and -53.6% [-58.3, -48.2], cached -40.5% and -46.1%; against the best further tuning of A on these seeds, post hoc, -47.3% and -46.6%); E-024 to E-026 (exploratory origin)
- Scope: MNIST MLP (D-008), 3,000 steps, S20w0 = `sel_frac` 0.2, `sel_mode` top, `sel_warmup` 0 and the hyperparameters of A1, seeds 2300 to 2319, FLOPs as counted by `src/flops.py` (SBT: uncached count of the released algorithm decisive, D-025); SBT tuned for `lr`, `wd`, `act`, `lr_schedule` with the 25-trial protocol of A on two selection seeds, beta 2, history 1,024 and one-epoch priming fixed
- Implications: the second confirmatory positive result of the project and the strongest: claims C-28, C-29 and C-30 can carry it, worded as in `paper/CLAIMS.md`. It is a controlled, compute-matched confirmation of a known family of methods (Selective-Backprop, online hard example mining), with a tuned baseline, five re-tunings of it and a tuned Selective-Backprop as references; it is not a new method, and it says nothing about wall-clock time, deeper networks or image data. Selective-Backprop tuned this way is not cheaper than A1 in uncached FLOPs but needs about a third fewer updates (F-026), so claims about it must say which count they use. S20w0 replaces S30 as the strongest arm; C-21 stays valid as written.
- Found / last re-verified: 2026-10-31 (recomputed from the raw logs on a fresh clone at b7cda46 with `analyze_prereg3.py` and, separately, `prereg3_extra.py`)

## F-026: The part of the no-warm-up saving that is not arithmetic is real (7% to 9% fewer steps, 40 seeds), a 10-step warm-up costs nothing visible, and tuned Selective-Backprop uses a third fewer updates at about the same FLOPs as A (exploratory contrasts on the `prereg-v3` logs and the earlier looks)
- Type: exploratory (descriptive groups and extra looks of E-027; not pre-registered tests)
- Status: tentative
- Confidence: medium for the pooled step reduction and the SBT description (40 and 20 paired seeds, same direction in each group of seeds); low for what causes any of it
- Evidence: E-027, E-025, E-024. S20w0 against S20 pooled over the three groups of seeds (40): FLOPs -16.0% [-20.2, -11.5] / -12.2% [-17.3, -7.1], steps -9.0% [-13.7, -3.9] / -7.1% [-12.6, -1.6]; on the 20 new seeds alone steps -9.1% [-15.6, -2.4] / -6.0% [-14.0, +2.3]. Of the FLOPs saving, 6.87 GFLOPs is the cost of 100 full steps over 100 selective steps (F-023). S20w10 against S20w0 -2.6% / +2.5% (intervals include 0); S20w10 against S20 -13.9% / -13.2%. S15 against S20 -4.3% / -4.3% (intervals touch 0); S20w0 against S15 -12.3% [-20.0, -4.2] / -7.1% [-15.6, +0.9]. Random control R20w0 +32.2% against A1 at 0.97 and, with 17 of 20 runs never reaching 0.975, at least +15.4% there. SBT against A1: uncached -3.7% [-12.9, +6.6] / +10.3% [+1.6, +19.7], cached -13.3% / -5.0%, updates -32.7% / -35.7%
- Scope: as F-025 (MNIST MLP, A1's hyperparameters for S arms, tuned SBT, FLOPs)
- Implications: (1) Dropping the warm-up pays twice, by not spending full steps (arithmetic) and by reaching the target in about 7% to 9% fewer steps (a learning effect that look 2 could not separate from zero and 40 seeds can). (2) A warm-up of 10 steps is as good as none in two groups of seeds (look 2 and here), so nothing in the data favours a long warm-up; this does not explain why and does not cover 25 steps, which look 2 found worse. The optimizer-state and step-at-zero explanations (F-024) stay unsupported. (3) Between kept fractions 0.15 and 0.2 the data do not decide (a few percent at most); the choice of 0.2 is not shown to be better than 0.15 and 0.2 was not tuned. (4) Selection by loss, not by chance, produces the saving (random rows are worse than the baseline). (5) Tuned Selective-Backprop is not a cheaper route than A1 in uncached FLOPs; its advantage is in the number of updates, which matters only if an update's cost (in time) is dominated by something that FLOPs do not count (not measured here). Replaces nothing; adds to F-022 and F-023.
- Found / last re-verified: 2026-10-31 (recomputed from the raw logs on a fresh clone at b7cda46)

## F-027: Next to backpropagation, no oracle signal (exact gradient, damped inverse, bounded Gauss-Newton direction) speeds up training in relu, and the exact gradient is inert at any strength (check B)
- Type: exploratory
- Status: tentative
- Confidence: medium for relu (10 paired seeds, intervals mostly inside about +-9%, three signal types agree); low for tanh (single tuning of the baseline, verdict INCONCLUSIVE)
- Evidence: E-029. Relu, steps to 0.97 / 0.975 against arm A: F' -1.6% / -1.4%, Q -0.5% / +4.0%, Pr +0.5% / +2.9% (all intervals contain 0); P diverges without a bound (h_var 4e3, no run reached 0.97). Phase 1 (3 seeds): F' at rho 0.3, 1, 3 within about 12% of A in both activations. Tanh: F' -6.6% / +4.7%, Q +0.4% / -1.6%, Pr +9.7% / +8.2%, P +24.7% / +39.2%; the only difference that excludes 0 in the helpful direction is Q at lr x0.5 in tanh at 0.97 (-11.8% [-18.6, -3.9]), not at 0.975 and without a matched arm A control. Verdicts by the rule fixed in advance: relu NO HELP, tanh INCONCLUSIVE, phase 3 INCONCLUSIVE in both.
- Scope: MNIST MLP, AdamW, 3,000 steps, the baseline's tuned configuration in each activation, 10 paired seeds (710 to 719), oracle directions from the exact Jacobian in float64, strength chosen on 3 other seeds.
- Implications: the Study 1 null is not caused by the quality of the learned inverse, nor by the strength of the signal (with F-014): the signal does not help whether learned or exact, small or strong. The comparison to read is the paired one against A; the oracle arms against A2 look 21% to 23% faster only because A2 is a worse tuning (A2 against A +27.1%), a reminder that tuning noise (C-10) is as large as the effects tested. Feeds C-12, C-18.
- Found / last re-verified: 2026-11-26 (analysis re-run from the committed raw logs, tables identical)

## F-028: With backpropagation cut at the middle state, the learned inverse trains the lower layers no better than a frozen random one, and nothing reaches 0.975 (check D)
- Type: exploratory
- Status: tentative
- Confidence: low to medium (10 paired seeds; R1 uses the weak t4 tuning; relu runs collapsed and are uninformative about sufficiency)
- Evidence: E-030 and E-028. Tanh: R1 reached 0.97 in 5 of 10 seeds and 0.975 in 0 (+100.8% steps), R4 (frozen random G) 8 and 0 (+91.3%), R1w (300 backprop steps first) 10 and 3 (+61.7%), R2 (oracle P) 0 and 0 (final accuracy 0.730); final accuracy of R1, R1w, R4 is 0.970 to 0.973 against 0.979 for A. Relu: R2 and R4 ended at 0.516 and 0.110 with h_var of 1e6 and 9e9. Verdict by the rule fixed in advance: R1 UNCLEAR, R4 PARTIAL, R1w PARTIAL, R2 INSUFFICIENT.
- Scope: as F-027; replacement means `z = up(h.detach())`, meeting weight 1 (summed squared error); R1's configuration from t4 (selection score 455 GFLOPs, 1 of 2 seeds reaching).
- Implications: the signal is not sufficient to carry the lower half, and the learned G adds nothing over a fixed random matrix, which fits the redundancy reading and a feedback-alignment-like effect for the part of the signal that does reach the lower layers. It does not show that no replacement works: the relu collapse (a hypothesis: the unbounded squared target) and the weak R1 tuning leave that open. Feeds C-19.
- Found / last re-verified: 2026-11-26

## F-029: Retuning the baseline in tanh makes the tanh baseline 18% slower than the relu one, and arm D's tanh advantage over it is at most 10% in steps (one target) (checks B and D)
- Type: exploratory
- Status: tentative
- Confidence: low to medium (one tuning per activation; the relu pair of independent tunings differs by 27%)
- Evidence: E-029 phase 2: tanh baseline against relu baseline +18.2% [+10.7, +26.6] / +14.5% [+4.9, +24.0] in steps; arm D as tuned in tanh against A in tanh -9.7% [-15.7, -3.3] / -0.6% [-8.2, +8.6], against A in relu +6.8% [-0.5, +14.6] / +13.8% [+7.8, +20.0]; E-028 (t13 winner 240.3 GFLOPs). A2 against A in relu +27.1% [+22.4, +31.8] / +19.2% [+11.1, +26.4] (same code, two tunings).
- Scope: as F-027, steps and not FLOPs; arm D costs 22.9% more FLOPs per step (C-07).
- Implications: when the baseline is tuned in the same activation, arm D's tanh advantage shrinks to about 10% in steps at one target and about 0 at the other, which is a loss in FLOPs once the per-step cost is counted (about +11% at 0.97, +23% at 0.975). It is a descriptive comparison of arm D with its tanh tuning, not a test. Tuning noise between two independent tunings (27%) is larger than any oracle effect, so a tanh A2 is needed before reading tanh verdicts. Feeds C-34.
- Found / last re-verified: 2026-11-26

## F-030: In tanh the oracle signal does not help once the learning rate is matched; the E-029 tanh baseline was under-tuned by about 16% (mb2)
- Type: exploratory
- Status: tentative
- Confidence: medium (10 fresh paired seeds; two tunings of the tanh baseline now agree on the direction; the rule's own verdict is INCONCLUSIVE and the NO HELP reading is post-hoc)
- Evidence: E-032, E-031. Q at lr x0.5 against A at lr x0.5: +5.7% [-2.1, +13.4] / +5.4% [0.0, +11.6]; F' +0.4% / +4.0%; Q at lr x1 -6.5% / +1.3% (intervals contain 0). A at lr x0.5 -16.4% [-22.2, -9.6] / -8.9% [-16.1, -1.1] and A2 -16.4% [-23.2, -8.9] / -5.3% [-13.5, +4.3] against A. Verdict by the rule fixed in advance: INCONCLUSIVE (the lower interval end of Q at lr x1 against A is -15.6% at 0.97).
- Scope: as F-027, tanh only, seeds 720 to 729; the matched control is arm A at the halved learning rate of the t13 configuration.
- Implications: the one favourable tanh difference of F-027 (Q at lr x0.5) was the learning-rate effect, so tanh now agrees with relu: no oracle signal helps next to backpropagation. The t13 baseline was too slow, so E-029's tanh comparisons against it, among them arm D's -9.7% at 0.97, were biased towards the signal arms; with a baseline 16% faster (different seeds) that advantage disappears (amends F-029). Tuning noise between two independent tunings is again about 16% to 27% (relu A2 +27%), larger than any oracle effect.
- Found / last re-verified: 2026-11-27 (analysis re-run from the committed raw logs, tables identical)

## F-031: With the radial component of the meeting gradient removed, the signal alone trains the lower half in relu (10 of 10 seeds to 97.5%) but at 20% to 44% more steps and no FLOPs saving; the learned G is no better than a random one (md2)
- Type: exploratory
- Status: tentative
- Confidence: low to medium (10 paired seeds; only R1b is tuned; the unbounded collapse of E-030 was on other seeds; a first-order bound)
- Evidence: E-033, E-030. Reached 0.97 / 0.975: R1b 10/10 and 10/10, R4b 10/10 and 10/10, R2q, R2qb 10/10 and 10/10, R2pb 10/10 and 9/10; steps against A +20% to +44% (0.97) and +20% to +62% (0.975); final accuracy 0.976 to 0.978 against 0.980. FLOPs to target: R4b +28.6% [+13.8, +44.2] / +27.2% [+18.3, +36.3], R1b +69.4% / +57.5%. Verdicts by the rule of check D: PARTIAL for all five.
- Scope: as F-028 in relu; bounded means the component of the meeting gradient along h removed per example (exact for the oracle arms, first order for the others).
- Implications: (1) sufficiency is not ruled out (this refines F-028, whose relu runs collapsed): in relu the meeting signal can carry the lower half alone if it is bounded, and the collapse of E-030 is consistent with the unbounded drift of h. (2) It does not pay in this network: the upper half is 13% of the forward multiply-adds, so cutting the backward pass through it saves less than the frozen G costs, and the arms need more steps. (3) The learned inverse again adds nothing over a frozen random one. The remaining open question is a network whose upper half dominates the cost.
- Found / last re-verified: 2026-11-27

## F-032: A forward chain and a backward chain that meet train to 97.5% on MNIST, but never beat a plain shallow network, and the backward chain adds nothing over a table of ten prototypes (Study 1b)
- Type: exploratory
- Status: tentative
- Confidence: medium for "no group excels" (the gaps to the shallow network are 15% to 107% in FLOPs, larger than the 16% to 27% tuning noise); low for every smaller difference (k, label code, chain against table: the differences are about the size of the tuning noise)
- Evidence: E-035, E-034. Every group reaches 0.97 and 0.975 on 10 of 10 fresh seeds (final accuracy 0.977 to 0.982). Against the shallow network S (0.9809, 134.0 GFLOPs to 0.975): M1m +41.6% [+33, +50], M1t +21.5% [+9, +34], M1h +28.3% [+21, +36], M2m +32.9% [+27, +41], M3m +49.9% [+41, +59]. Against arm A (0.9804, 208.6): M1m -9.0% [-14, -3] at 0.25 points lower accuracy; M3m -3.7% [-7, +0] at 0.13 points higher accuracy. Per step: A 155.1 M, S 104.7 M, M1m 108.8 M, M3m 155.2 M FLOPs. M1t against M1m -17.5% / -14.2%; M1h (same information as one-hot) against M1m -20.1% / -9.4%.
- Scope: the 4-layer MNIST MLP only (D-030: other networks and datasets are deferred by choice), one-hot class labels (plus a noise and a multi-hot code), 10 seeds, one tuning per arm, steps and FLOPs to 0.97 and 0.975. No group excels by the rule fixed in advance. Not tested: an emergent meeting point (k is fixed by the equal-cost rule and swept at 1, 2, 3), a label side richer than a class code, a network in which the shallow baseline is not already enough.
- Implications: (1) On MNIST the baseline is saturated by a single hidden layer (S: 0.9809, the same as the 4-layer A), so a method that moves cost between two halves has little to gain; the saving of the k = 1 arms against A is the smaller network (30% fewer FLOPs per step), partly paid back in 29% more steps. (2) With a one-hot code the backward chain is ten prototypes: it adds nothing over a table (and costs 4% per step), so the "backward process" carries no information that the label does not. A test of the idea needs a desired output with structure to go backward from (a richer or higher-dimensional target) and a task where the plain network is not enough; this is the open question, not a result. (3) The equal-cost rule for the meeting point is neither supported nor refuted: matching prefers k = 2 by 6%, the forward readout is flat between k = 1 and 3, and each k was tuned separately. (4) The forward readout is better than the matching readout only at k = 1 (+0.5 points).
- Found / last re-verified: 2026-11-28 (analysis re-run from the committed raw logs, tables identical)

## F-033: On Fashion-MNIST the selective backward pass of Study 2 (S20, A's hyperparameters) does not transfer: it needs more steps and plateaus 0.8 points lower; tuned Selective-Backprop has the best accuracy but costs more FLOPs than the baseline (setting study 1)
- Type: exploratory
- Status: tentative
- Confidence: medium for "S20 plateaus lower and reaches 0.89 on 1 of 10 seeds" (10 paired seeds, interval of the accuracy gap -0.92 to -0.69 points); low for the FLOPs comparisons (one tuning per arm; the S20 verdicts are artifacts of charging misses)
- Evidence: E-037, E-036. S20: final accuracy 0.8877 against A's 0.8958 (-0.81 points [-0.92, -0.69]); reaches 0.885 on 10 of 10 seeds and 0.89 on 1 of 10 (peak validation accuracy per seed 0.886 to 0.891); steps against A +66.7% [+53, +85] / +54.0% [+49, +59]; per step 86.3 MFLOPs against 155.1; FLOPs against A -7.2% [-15, +3] at 0.885 (INCONCLUSIVE by the margin rule). SBT: final accuracy +0.58 points [+0.47, +0.68], steps -26.3% / -31.3%, FLOPs +33.9% [+25, +45] / +30.9% [+19, +43] (333.1 MFLOPs per step, uncached count). S20 against SBT -30.7% / -34.5% (HOLDS by the rule; flawed at the high target, E-037).
- Scope: Fashion-MNIST, the 784-256-128-256-10 MLP, AdamW, 3,000 steps, targets 0.885 and 0.89 from the probe, S20 = 20% of the rows by loss, no warm-up, arm A's tuned hyperparameters (not tuned for S20), 10 seeds. Not tested: S at other kept fractions or with its own tuning on this dataset, SGD, other datasets, wall-clock.
- Implications: (1) The MNIST confirmation (E-027, H8) does not carry over to a second setting with unchanged hyperparameters (the planned claim C-24; this evidence is exploratory and does not settle it). (2) The cause is not established; one reading is that the highest-loss rows are the least informative ones on a task with ambiguous classes (the plateau, not the speed, is what drops), which a larger kept fraction or a warm-up would test (F-035: a larger fraction removes the plateau, a warm-up does not; the reading is not supported). (3) Selective-Backprop's higher plateau suggests it acts as more than a speed-up on this dataset; its FLOPs cost is the uncached forward pass of the released algorithm (the cached count, `flops_cached`, is logged and was not analysed here).
- Found / last re-verified: 2026-11-28 (analysis re-run from the committed raw logs, table identical)

## F-034: On Fashion-MNIST the meeting loss and deep supervision do not help, and the meeting network matches the shallow network's accuracy at 7% to 14% more FLOPs; the equal-cost meeting node is the best one here (setting study 1)
- Type: exploratory
- Status: tentative
- Confidence: medium (10 paired seeds; the re-tuning shift of A is small here, 2%, so differences of 10% and more are readable; one tuning per arm)
- Evidence: E-037. D against A +36.0% [+24, +49] / +24.2% [+19, +30] (NO HELP); B against A +3.7% [-6, +14] / -3.0% [-12, +5]. M1m against A -21.4% [-28, -13] / -26.8% [-29, -24] and against S +14.4% [+6, +24] / +6.8% [+2, +11] at equal accuracy (0.8956 against 0.8958 and 0.8957; M1m minus A -0.01 points [-0.12, +0.09]); M1t (table of ten prototypes) against S +8.9% [+4, +14] / -1.8% [-6, +3]. FLOPs per step: A 155.1, M1m 108.8, S and M1t 104.7 M; steps to 0.885: A 1,500, S 1,525, M1m 1,680, M3m 1,375. Matching family to 0.89 (GFLOPs): k = 1 219.7, k = 2 256.7, k = 3 272.3; the forward readout beats the matching readout by 0.43 points at k = 1 only. Group verdicts: no EXCELS; M1m and M1t COMPETITIVE.
- Scope: as F-033; Study 1b with a one-hot class code only (the noise and multi-hot controls were not run); the deep supervision arm is the plain B of the MNIST studies.
- Implications: (1) The two negative Study 1 results (E-008, F-028) repeat on a second dataset. (2) The meeting network reaches the accuracy of the plain networks, but it does not beat a plain shallow network on FLOPs here either; its saving against A is the smaller network. (3) The backward chain adds nothing over a table of ten prototypes. (4) The equal-cost rule picks the cheapest node and that node is the best on this dataset, while on MNIST k = 2 was better by 6% (F-032); the rule is not refuted by either dataset, but both are consistent with "the cheapest forward chain wins" because steps are about the same across nodes. Where the shallow network is not enough (deeper network, harder data) is still untested.
- Found / last re-verified: 2026-11-28 (analysis re-run from the committed raw logs, table identical)

## F-035: On Fashion-MNIST the selective backward pass works at a kept fraction of 0.3 to 0.5 (about 30% to 38% fewer FLOPs than A at A's accuracy) but not at 0.2; at equal fraction, choosing rows by loss beats choosing at random (setting study 2)
- Type: exploratory
- Status: tentative (the fraction 0.3 against A is confirmed in F-036)
- Confidence: medium for "0.2 plateaus lower and 0.3 / 0.5 do not" (10 paired seeds, same seeds as F-033; the intervals of the accuracy gap to A are -0.92 to -0.69 points at 0.2 and -0.02 to +0.24 at 0.3); low for the size of the FLOPs gain (the fractions were chosen after S20 failed, 7 comparisons, one tuning per arm, margins are not confirmed)
- Evidence: E-039, E-038. Against A (232.6 / 300.0 GFLOPs, accuracy 0.8958): S30 -33.4% [-39, -27] / -38.4% [-41, -35], accuracy +0.11 points [-0.02, +0.24]; S50 -29.3% / -30.6%, +0.00 points; S30w100 -26.5% / -34.9%; TS50 -35.8% / -35.5%, +0.15 points [+0.04, +0.27]; all reach both targets on 10 of 10 seeds. S20 (F-033), S20w100 (6 of 10 at 0.89) and TS20 (1 of 10) do not, and no trial of 25 in the tuning of kept fraction 0.2 reached 0.89 (E-038). R20 (20% of the rows at random) reaches neither target on any seed and ends at 0.8776, 1.0 point below S20. Against the tuned shallow network: S30 -2.9% [-10, +6] / -10.1% [-15, -6]; against Selective-Backprop: S30 about -50% FLOPs, accuracy -0.47 points. Rule outputs (pre-written): FIXED BY S30, S50, S30w100, TS50; plateau reading UNCLEAR (a gap in the rule: it had branches only for R20 higher than S20 or within 0.3 points of it, and R20 was lower).
- Scope: Fashion-MNIST, the 784-256-128-256-10 MLP, AdamW, 3,000 steps, targets 0.885 and 0.89, 10 seeds (2500 to 2509); kept fractions 0.2, 0.3, 0.5 only; warm-up 0 or 100; top-by-loss or random rows; no SGD, no other dataset, no wall-clock.
- Implications: (1) The Study 2 mechanism transfers to a second dataset, with a different best kept fraction: the MNIST value of 0.2 (E-027) is a setting to tune, not a constant; the claim C-24 stays open until a confirmatory run. (2) The loss-based choice of rows matters (R20 is worse than S20), and the reading in F-033 that high-loss rows are too noisy to train on is not supported at 0.3 to 0.5; what is lost at 0.2 looks like too few rows per step, though this is untested. (3) A confirmatory run on fresh seeds should fix S30 (and S40 or S50) in advance and report reach as well as FLOPs. (4) The pre-written plateau rule needs a branch for R20 lower than S20.
- Found / last re-verified: 2026-11-29 (analysis re-run from the committed raw logs, table identical)

## F-036: On Fashion-MNIST, selecting the 30% highest-loss rows needs 32% and 37% fewer FLOPs than tuned A at the same accuracy and about half the FLOPs of tuned Selective-Backprop, but only 4% to 6% fewer than the tuned shallow network (20 paired seeds; H11, H13 supported, H12 refuted)
- Type: confirmatory (the hypotheses were generated from the exploratory findings F-033 and F-035 and pre-registered in `prereg-v4` before any final seed)
- Status: supported (H11, H13); refuted (H12)
- Confidence: high for H11 and H13 inside their scope (20 of 20 seeds cheaper at both targets, intervals far from the margins, small re-tuning shift, accuracy equal within +-0.1 points, verdicts reproduced from the committed logs); high for the refutation of a 10% gain over the shallow network, with the caveat that at the high target a smaller gain (about 6%) is distinguishable from zero
- Evidence: E-040. S30 against A -32.2% [-36.2, -27.3] / -37.3% [-41.5, -33.0] (shift 0.0% / 2.7%), final accuracy difference -0.0 points [-0.1, +0.1]; against tuned Selective-Backprop (uncached) -48.4% / -52.1%; against the tuned shallow network -3.6% [-7.8, +1.2] / -6.1% [-9.3, -2.0]. Descriptive on the same seeds: the shallow network against A -29.6% / -33.2%; S20 reaches 0.89 in 4 of 20 seeds at -0.8 points accuracy (F-033 replicated); S50 is 9.5% / 12.5% dearer than S30.
- Scope: Fashion-MNIST, the 784-256-128-256-10 MLP, AdamW, 3,000 steps, targets 0.885 and 0.89, seeds 2700 to 2719, S30 = `sel_frac` 0.3, `sel_mode` top, `sel_warmup` 0 with the hyperparameters of A tuned on Fashion-MNIST (t17); FLOPs as counted by `src/flops.py` (Selective-Backprop on the uncached count, D-025); no wall-clock time, no other dataset, no deeper network, no SGD.
- Implications: (1) The selective backward pass transfers to a second dataset with its own tuned baseline and a re-chosen kept fraction (0.2 on MNIST, 0.3 here): the claim C-24 ("holds in a second setting") can be worded as holding against A and against Selective-Backprop, with the fraction a setting to tune, and with the shallow network as the honest competitor on this dataset. (2) On Fashion-MNIST a smaller network already gives about the same saving against A, so the selective pass is not a large improvement over a cheaper architecture in this setting (4% to 6%); on MNIST the comparison with the shallow network was not pre-registered. (3) F-035 (tentative) is confirmed for the fraction 0.3; the reading that loss-based selection beats random rows (R20) stays exploratory. (4) The next questions are the deep plain MLP with SGD (D-033), where backprop should be weaker, and the CIFAR-10 settings.
- Found / last re-verified: 2026-11-29 (analysis re-run from the committed raw logs, output and CSV identical)

## F-037: On a deep plain MLP (depth 10) trained with SGD on MNIST, the selective backward pass needs 43% and 47% fewer FLOPs than tuned A; the meeting loss costs 130% and 83% more; deep supervision is within the re-tuning noise (check C)
- Type: exploratory
- Status: tentative
- Confidence: medium for the selective backward pass (10 paired seeds, 10 of 10 reach both targets, the interval of the gain excludes the 15% margin and the 7% / 9% re-tuning shift of A, accuracy +0.2 points); medium for the meeting loss being worse (6 of 10 seeds reach 0.97, intervals far above 0); low for B (inside the shift) and for M (equal-cost node, no shallow control; one tuning per arm on 2 selection seeds)
- Evidence: E-042. Against A (132.4 / 307.6 GFLOPs, final accuracy 0.9725): S -42.8% [-46, -39] / -47.3% [-50, -45] (accuracy 0.9744), HOLDS; M -33.7% / -26.9% (0.9759), HELPS; B -12.7% / -8.1% [-15, +2], INCONCLUSIVE; D +129.7% / +83.0% and +163% / +99% against B, REFUTED; A2 against A -6.9% / -8.7% (the shift). At the tuned settings the gradient-norm ratio first/last layer is 3.1 to 4.0 for the tanh arms and 0.69 for D (DR-030): the weak-backprop premise was not met, although it was met in the probe (relu, ratio 0.038).
- Scope: MNIST, DeepMLP depth 10 width 128 (the smallest depth that trains with SGD and default initialization, E-041), SGD momentum 0.9, 3,000 steps, targets 0.95 / 0.97, seeds 2800 to 2809; S = `sel_frac` 0.3 no warm-up with its own tuning (t20); no confirmatory run; no wall-clock; one depth; activations chosen per arm by the tuning.
- Implications: (1) The result of F-033 to F-036 (selective backward pass works, meeting loss and deep supervision do not) repeats on a third setting; the selective backward pass is the only family that saves in every setting tried, now also where backprop is not weak (so the mechanism needs no weak-backprop premise, a hypothesis to test). (2) Check C did not test its own premise: whether the meeting loss helps when backprop is weak remains open; a relu-only retune at depth 10 would test it. (3) The claim C-20 can be worded as "does not reduce FLOPs in a deep plain MLP with SGD (tuned, one depth)" with the premise caveat; C-24 gains a third setting. (4) The M saving is not evidence for the meeting mechanism.
- Found / last re-verified: 2026-11-30 (analysis re-run from the committed raw logs, output and CSV identical)

## F-038: On CIFAR-10 with flattened pixels the selective backward pass and Selective-Backprop do not reach the targets and lose at equal FLOPs; deep supervision reaches them with 20% and 25% fewer FLOPs (setting study 3)
- Type: exploratory
- Status: tentative
- Confidence: medium for the selective groups failing (0 of 10 seeds reach either target in S30, S50, TS30 and SBT; their accuracy at equal FLOPs is 0.34 to 0.48 against A's 0.53; no trial of 25 in the tuning of g_sel30 exceeds 0.4514); low for B (one of 5 margin comparisons, one tuning per arm, thin tuning of A, an accuracy gain beside the FLOPs gain); low for D and the meeting network (no effect or slower, thin tuning: 0 or 1 of 25 trials reached the target)
- Evidence: E-043, E-044. S30 / S50 / TS30: FAILS TO REACH, final accuracy 0.343 / 0.476 / 0.452 against 0.539 (A); at 870 GFLOPs 0.344 / 0.476 / 0.452 against 0.529. B against A: -19.6% [-24, -14] / -24.9% [-32, -17] FLOPs (shift of A 9.2% / 13.9%), accuracy +1.18 points [+0.88, +1.48], 10 of 10 seeds. D: +2.9% / -2.9%, no effect. M1m fails to reach (0 of 10), M1f 8 / 1 of 10, +26% / +18%. Not a result: the line S30 against SBT (both fail; E-044).
- Scope: CIFAR-10 on flattened pixels (3,072 inputs), 3072-256-128-256-10 MLP, AdamW, 3,000 steps, targets 0.53 / 0.535 from the probe (A's plateau 0.5404), 45,000 / 5,000 split, seeds 2900 to 2909; search spaces of the MNIST studies; one tuning per arm on 2 selection seeds, with 0 to 5 of 25 trials per arm reaching the selection target (A 2 of 25); no wall-clock; no confirmatory run.
- Implications: (1) The selective backward pass is not a method that saves FLOPs in every setting (F-033, F-035, F-036 and F-037 are positive; this is the first setting where it loses): it works where the model fits most rows (88% to 98% accuracy) and fails where it does not (54%). That is a hypothesis; the random-row control and a larger fraction would distinguish selection from the number of rows. (2) Deep supervision helped for the first time (E-008, E-037 and F-037 found no effect); it is one candidate, with a regularisation reading. (3) The meeting loss and the meeting network again give no saving. (4) A claim about the selective backward pass in `paper/CLAIMS.md` (C-24) must name the setting where it fails.
- Found / last re-verified: 2026-12-01 (analysis re-run from the committed raw logs, output identical)

## F-039: On CIFAR-10 with flattened pixels no selective variant of the other settings works: S20w0 collapses to chance, S30w100 and S70 do not reach the targets, and random rows at the same cost beat loss-selected rows by 15.8 points (setting study 3b)
- Type: exploratory
- Status: tentative
- Confidence: medium (10 paired seeds; the accuracy differences are many times their intervals; 40 runs plus the g1 runs; A's hyperparameters for every variant, none tuned)
- Evidence: E-045, E-044. Final accuracy (A 0.5391): S20w0 0.1012 (chance in 10 of 10 seeds after step 550), S30 0.3430, S30w100 0.4178, S50 0.4762, S70 0.5233, R30 0.5006. No variant reaches both targets in 8 of 10 seeds (S70 1 / 0). R30 minus S30 +15.76 points [+14.56, +16.89]: LOSS SELECTION LOWERS ACCURACY. Accuracy rises strictly with the kept fraction (0.2, 0.3, 0.5, 0.7, 1.0).
- Scope: CIFAR-10 on flattened pixels, 3072-256-128-256-10 MLP, AdamW, 3,000 steps, targets 0.53 / 0.535, seeds 2900 to 2909, A's tuned hyperparameters (lr 0.0014, wd 0.0035, cosine, relu) with the selective keys; one tuning pass (t22) for A only; no wall-clock; no confirmatory run.
- Implications: (1) In this setting the harm comes from choosing rows by loss; the MNIST winner S20w0 does not transfer here at all (it collapses), and the warm-up of 100 steps helps (0.418 against 0.343 at 0.3) but not enough. (2) With F-038 the selective backward pass has a clear scope so far: it saves FLOPs where the network fits most rows (MNIST 98%, Fashion-MNIST 89%, the deep MLP 97%) and not at 54% accuracy on flattened CIFAR-10. This is a hypothesis about the cause; the tests so far separate selection from row count only. (3) The claim C-24 and any claim about the selective backward pass must name this failure (`paper/CLAIMS.md`, not edited here). (4) A tuned S at fractions above 0.5 or a loss-selection rule that mixes in random rows would be the next lead, not part of this study.
- Found / last re-verified: 2026-12-01 (analysis re-run from the committed raw logs, output identical)

## F-040: With a small CNN on CIFAR-10 images the selective backward pass again fails (loss selection costs 21 points against random rows) and the meeting loss fails; deep supervision beats the first tuning of A by 21% to 26% but the better-tuned A by only 6% to 8% (setting study 4)
- Type: exploratory
- Status: tentative
- Confidence: medium for the selective groups failing (0 of 10 seeds reach either target; accuracy 0.39 / 0.55 / 0.60 against 0.63; at equal FLOPs behind A at every budget); medium for the meeting loss failing (0 of 25 tuning trials and 0 of 10 seeds reach the targets); low for deep supervision (the verdict depends on which tuning of A is the reference; one tuning per arm on 2 selection seeds)
- Evidence: E-046, E-047. Against A (1088.7 / 1223.8 GFLOPs, accuracy 0.6328): S30, S50, R30, D FAILS TO REACH (final accuracy 0.393, 0.547, 0.602, 0.559); B HELPS (-21.4% [-31, -11] / -26.2% [-37, -13], accuracy +2.98 points), shift of A 16.8% / 20.1%; against A2 (905.9 / 977.5, accuracy 0.6560) B is -5.6% [-15.5, +4.6] / -7.6% [-16.8, +1.0] and +0.66 points [-0.33, +1.65]. R30 minus S30 +20.83 points [+19.26, +22.50]: LOSS SELECTION LOWERS ACCURACY.
- Scope: CIFAR-10 images, a 0.30 M parameter CNN (8, 16, 32 channels, no pooling or normalization), AdamW, 3,000 steps, targets 0.63 / 0.635 from the probe (plateau 0.6428), seeds 3200 to 3209, selective groups at A's (t24) hyperparameters; one tuning of A shown weak by a second tuning; no tuned selective arm, no meeting network, no Selective-Backprop (D-037); no wall-clock; no confirmatory run.
- Implications: (1) With F-038 and F-039 the selective backward pass fails on CIFAR-10 pixels in both an MLP and a small CNN; it works on MNIST-like data (F-033, F-035 to F-037). The hypothesis that it needs a network that fits most rows is neither supported nor refuted: this CNN fits CIFAR-10 only to 64% to 66%. The scope of any claim about the selective backward pass has to say where it fails. (2) Deep supervision is a candidate in two CIFAR-10 settings, with a gain over a well-tuned A of 6% to 13%; a confirmatory plan would use the better reference and a margin chosen with that gain in mind. (3) The meeting family has now failed to save FLOPs in every setting tried (F-034, F-036, F-037, E-044, E-047).
- Found / last re-verified: 2026-12-03 (analysis re-run from the committed raw logs, output identical)
