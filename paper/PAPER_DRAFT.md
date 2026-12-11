<!--
LIVING DRAFT RULES (docs/GUIDE.md, Section 7)
1. No numeric or comparative claim without a claim ID like [C-07].
2. Every claim ID has evidence IDs in paper/CLAIMS.md.
3. When a finding changes status, re-check every claim that cites it.
4. Each section keeps a status header (skeleton | draft | stable) and the date it was last checked against docs/FINDINGS.md.
5. Write stable parts early (Method, Setup); Results last.
6. Record limitations as soon as you know them.
Terminology must match docs/METHOD.md. Related Work must match the novelty statement in docs/LITERATURE.md.
One paper, not two: see paper/PAPER_PLAN.md (split triggers). [C-xx] marks with square-bracket text inside a claim are open until the check that supports them has run.
-->

# Which Ideas Actually Save Compute? A Pre-Registered, Compute-Matched Study of a Target-Propagation Auxiliary Loss, a Selective Backward Pass and Deep Supervision in Five Settings (working title)

Status: draft | Version: v0.4 | Last checked against FINDINGS: 2026-12-06 (all sections against F-001 to F-042 and claims C-01 to C-41; scope table in `docs/notes/cross-setting-summary.md`)

## Abstract
Status: draft | Depends on: all sections | Checked: 2026-12-06
Problem: claims that a training idea saves compute are easy to make and hard to trust (tuning noise, unfair baselines, uncounted costs). We test three ideas against a tuned baseline with every FLOP counted (FLOPs to reach a target validation accuracy, 20 paired seeds, rules and seeds fixed by a git tag before the final runs) in five settings: MNIST, Fashion-MNIST, a deep MLP trained with SGD, CIFAR-10 pixels with an MLP and CIFAR-10 images with a small CNN [C-41].
Results. (1) A target-propagation auxiliary loss next to backpropagation (the "meeting loss") did not reduce FLOPs-to-target: it needed about 36% more on MNIST [C-09] although its gradient is aligned with the task gradient [C-03], and neither it nor a forward-and-backward "meeting network" saved FLOPs in any of the five settings [C-40]; the mechanism checks (exploratory) point to redundancy with backpropagation [C-15 to C-19, C-35]. (2) Running the backward pass only through the highest-loss rows saved 35% to 49% of the FLOPs on MNIST [C-21, C-28] and 32% to 37% on Fashion-MNIST, against 4% to 6% against a tuned shallow network [C-24]; it saved 43% to 47% in a deep MLP with SGD (exploratory) [C-38], and it failed on both CIFAR-10 settings, where random rows at the same cost beat the highest-loss rows by 16 to 21 points [C-39]. (3) Deep supervision, which gave no gain on MNIST [C-08], needed 11% to 13% fewer FLOPs than the baseline on CIFAR-10 pixels and 24% to 30% fewer with the CNN, pooled over three tunings of each arm, or 12% to 15% and 7% to 12% against the baseline's best tuning [C-37]. No idea works in all five settings [C-41].
Protocol lessons: two tunings of the same baseline that tied at selection differed by up to 34% on fresh seeds [C-10]; rankings depend on how "reaching a target" is defined [C-11]; the reference tuning decides the size of a small gain [C-36, C-37]. Scope: weak networks, FLOPs not wall-clock time [C-23], five settings [C-41]. Write this last.

## 1. Introduction
Status: draft | Depends on: H1 to H4, H6 to H17, LITERATURE | Checked: 2026-12-06
- The cost of training and the credit-assignment path; why a fair, compute-matched test is needed.
- Study 1 in one paragraph: the loss is the simplified difference target propagation (SDTP) target at a middle layer [C-05]; the contribution is the study, not the loss. It was pre-registered before the final seeds, and it is a null result [C-09]. Study 1b replaces the single loss with a network whose forward chain and backward chain meet; it is a null result too [C-40].
- Study 2 in one paragraph: backpropagating only the rows that matter. This is known (Jiang et al. 2019, selective backprop); we contribute a compute-matched test with tuning noise controlled and a map of where it works [C-21, C-28, C-24, C-39].
- Study 3 in one paragraph: deep supervision, a known idea (Lee et al. 2015), refuted on MNIST [C-08] and confirmed, with a symmetric re-tuning of both arms, on CIFAR-10 [C-36, C-37]. It was picked up after exploratory runs showed it as the only family that worked there, so the confirmation is pre-registered separately (prereg-v5, prereg-v6) and says so.
- Contributions, each a claim ID: [C-09] [C-40] the null results for the meeting loss and the meeting network; [C-15] to [C-19] the mechanism; [C-10] [C-11] [C-12] protocol lessons; [C-21] [C-28] [C-24] the selective-backward confirmations; [C-39] its failure on CIFAR-10 and the control that locates the cause; [C-37] deep supervision on CIFAR-10; [C-41] the map of which idea works in which setting. State plainly that the paper does not depend on any single one of them (`paper/PAPER_PLAN.md`).

## 2. Related work
Status: draft | Depends on: LITERATURE.md ("Systematic search 2026-12-08") | Checked: 2026-12-08 (logged search, 13 queries, titles only, 17 full texts fetched and queried with a summarising tool; one search tool; a second logged search is still to do)
- Target propagation, difference target propagation \cite{lee2015dtp}, simplified DTP \cite{bartunov2018scal}: our target is the SDTP target [C-05]; theory \cite{meulemans2020tp}; fixed-weight variants \cite{shibuya2023fwdtp}; feedback alignment \cite{lillicrap2014random} and direct feedback alignment \cite{nokland2016dfa}. Prior work used these as *replacements* for backpropagation and judged final accuracy, not compute.
- Auxiliary and deep-supervision losses \cite{lee2015dsn}, including the paper-versus-code difference in how the companion objective fades; deeper networks with auxiliary branches \cite{wang2015training} (judged by accuracy). The closest cost measurement found is steps to 70% training accuracy for an initialisation scheme on deeply supervised nets, against an untuned He-initialisation baseline \cite{kim2026liondg}; we found no paper measuring deep supervision in counted FLOPs-to-target against a tuned baseline (logged search 2026-12-08, 13 queries; absence from a search is not proof of absence) [C-37]. Local layer-wise losses replace backpropagation in hidden layers \cite{nokland2019local}; no paper found adds a target-propagation-style signal next to backpropagation and measures FLOPs to a target, nor a label-side network meeting a forward network at a middle node [C-09] [C-40]. Ladder networks \cite{rasmus2015ladder}.
- Selective and importance-based backward passes \cite{jiang2019biggestlosers}; importance sampling \cite{katharopoulos2018not}, online batch selection \cite{loshchilov2016online}, Ordered SGD \cite{kawaguchi2020ordered}, OHEM \cite{shrivastava2016ohem}; a top-fraction backward skip in a bandit setting \cite{osband2026spark}. Published results on clean CIFAR-10 with large residual networks show loss-based selection roughly tied with random or modestly better: 1.2-1.5x faster to a target test error for Selective-Backprop on a Wide ResNet \cite{jiang2019biggestlosers}, no consistent gain over random \cite{balles2023negative}, a train-loss baseline within a point of uniform \cite{hong2024divbs}, better than uniform on MNIST and most CIFAR-10 settings but not CIFAR-100 \cite{song2019carpe}; it fails mainly under label noise \cite{hu2021loss}, and high-loss points are argued to be noisy or less relevant \cite{mindermann2022prioritized}. Our CIFAR-10 failure, with top-loss rows 15.8 and 20.8 points worse than random rows at the same cost [C-39], is therefore not predicted by this literature: it is in another regime (small, poorly fitting networks, deterministic top-k, a 3,000-step horizon, no label noise) a later check shows that Selective-Backprop's percentile rule, untuned, does not collapse there (60.5% and 61.4% final accuracy against 62.9% for the baseline) but needs 2.3 to 4.4 times the FLOPs once selection passes are charged, and that flipping 20% of MNIST labels erases the selective pass's saving without a collapse of that size [C-44]; a ten-seed per-row study finds the 30% highest-loss rows only partly stable across seeds (Jaccard index 0.35 against 0.18 by chance) and, in clean data, far from the loss of injected flipped labels (0.68% of rows reach the median flipped row's loss, a post-hoc comparison), so a 10%-flip-like mechanism does not look responsible, although noise of lower prevalence is not excluded [C-45]; and Selective-Backprop tuned on this network with the same 25-trial protocol needed 78% to 81% more FLOPs than the baseline with half the rows kept (8 of 10 seeds reach the targets), and with a third kept no tuning trial reached the targets in 3,000 steps, and the best of those trials, run afterwards (post hoc), reached them in 1 of 10 seeds at the lower target and none at the higher (final accuracy 61.1% against 63.3%) [C-46, C-47]; we do not claim to explain the CIFAR-10 failure. On MNIST-like data earlier work reports loss-based selection above uniform batches (about five times faster in epochs and wall-clock time with a small CNN \cite{loshchilov2016online}; an MNIST MLP at rates of 0.10 to 0.25 \cite{dong2021obftf}), without FLOPs, a compute-matched tuned baseline or a random-rows control. What we add is a FLOPs-matched map beside confirmed successes on MNIST-like data [C-41].
- Evaluation methodology \cite{schmidt2021crowded}: budgets, schedules, seeds, re-tuning noise; training-efficiency claims \cite{kaddour2023notrain}; why FLOPs, parameters and speed can disagree \cite{dehghani2022efficiency} [C-23].
- How this work differs: must match the novelty statement in `docs/LITERATURE.md` and the check of prior work done before the selective test.

## 3. Method
Status: draft | Depends on: METHOD.md v1.6 | Checked: 2026-12-06

### 3.1 Notation and the meeting loss
`x`, `y`, one-hot `e_y`; the network splits at a middle layer into `F_low` and `F_up`; `G` maps class probabilities to the middle space; `sg` is stop-gradient. With `h = F_low(x)`, `z = F_up(h)`, `p = softmax(z)`:

```
L_task = CE(z, y)
L_inv  = || G(sg(p)) - sg(h) ||^2          # trains G only
b      = sg(h) + G(e_y) - G(sg(p))          # a constant per-example target for h
L_meet = || h - b ||^2                      # trains F_low only, through h
L      = L_task + lam_inv * L_inv + lam_meet(t) * L_meet,   lam_meet(t) = lam_meet * min(1, t / T_warmup)
```

The auxiliary use (backpropagation kept for `L_task`) is the difference from earlier work [C-05].

### 3.2 Arms and controls
A plain network; B deep supervision (companion head on `h`); C autoencoder auxiliary; D the meeting loss; E a lower-layer learning-rate control; F an exact-gradient-target control (near-inert as defined, because its scale is tied to `lam_meet`; the repaired control F' adds the exact gradient at an explicit multiple of the task gradient and is also inert [C-12]); variants V1 (noisy inverse), V2 (augmented output), V3 (frozen random `G`). Definitions: `docs/METHOD.md`.

### 3.3 The selective backward arm (S)
Forward pass on the whole batch under no gradient, keeping the activations; per-example losses come for free. Select `k = ceil(sel_frac * B)` rows, the highest-loss ones (or random rows as a control); run a hand-written backward pass for the plain MLP on the selected rows only, with the gradient divided by the full batch size; use the full backward pass during a short warm-up. The hand-written backward matches autograd exactly and the FLOP count is exact [C-25].

### 3.4 The meeting network (Study 1b)
A forward chain from the input and a backward chain from the desired output (the one-hot class code) that meet at a node chosen by an equal-cost rule; the forward readout and a matching readout are both evaluated, and a table of ten class prototypes replaces the backward chain as a control [C-40]. The shallow network with the same forward width is the competitor: it is the honest baseline for any saving that comes from a smaller network. Definitions: `docs/notes/meeting-network.md`.

### 3.5 Networks of the other settings
A deep plain MLP (10 layers, width 128) trained with SGD with momentum, for the check of the meeting loss and the selective pass where backpropagation was expected to be weak [C-20, C-38]. A small plain CNN (three convolution layers of 8, 16 and 32 channels, no pooling or normalization, 0.30 M parameters) for CIFAR-10 images; the selective backward pass for convolutions is hand-written on top of `aten.convolution_backward` and matches autograd (tests), and the FLOP count follows the selected rows. Deep supervision (arm B) puts a companion classifier head on the middle state, as in the MLP.

### 3.6 Cost analysis
Per-step overheads relative to the baseline: meeting loss, deep supervision, autoencoder [C-07]; selective backward [C-25]. All FLOPs are counted with the exact counter (validated against the analytic count, F-001); wall-clock is reported separately, for MNIST only [C-42]. Time per update relative to the baseline (loader included / images in memory): S30 1.00 / 0.90, S20w0 1.05 / 1.02, Selective-Backprop 2.86 / 2.26 [C-42].

## 4. Experimental setup
Status: draft | Depends on: D-003 to D-008, D-014, D-017 to D-019, D-030 to D-040 | Checked: 2026-12-06
- **Data.** MNIST with a fixed train/validation split (D-008); Fashion-MNIST, CIFAR-10 on flattened pixels and CIFAR-10 images with the same kind of split (45,000 / 5,000 for CIFAR-10); the test set is not used until the end.
- **Model.** A plain MLP (784-256-128-256-10 for MNIST and Fashion-MNIST, 3072-256-128-256-10 for CIFAR-10 pixels) split at the middle layer; AdamW; 3,000 steps; batch size 128 for every arm; a small-batch control [C-22, C-27]. The other networks are in Sec. 3.5; the deep MLP uses SGD with momentum.
- **Targets and "reaching a target".** Two targets per setting, set by a probe run of the baseline before any comparison: validation accuracy 0.97 and 0.975 (MNIST), 0.885 and 0.89 (Fashion-MNIST), 0.95 and 0.97 (deep MLP), 0.53 and 0.535 (CIFAR-10 pixels), 0.63 and 0.635 (CIFAR-10 CNN). A target is reached at the first of two consecutive evaluations at or above it (D-018) [C-11]; a run that does not reach it is charged the whole run, so a failed arm shows a FLOPs figure that is a cost and not a saving. A 0.98 target on MNIST was too noisy on this validation set.
- **Tuning.** Equal-budget random search per arm (25 trials on 2 selection seeds) with seed-paired scoring by FLOPs-to-target (D-014, D-017); a second, independent tuning of the baseline as a noise floor [C-10]; for the deep-supervision confirmation, three independent tunings of each arm [C-37].
- **Pre-registered tests.** Hypotheses, thresholds, seeds and the three-way rule (supported, refuted, inconclusive; a margin of 5% to 15% by hypothesis, D-019) were fixed and tagged before any final seed: prereg-v1 (meeting loss, [C-09]), prereg-v2 and v3 (selective backward on MNIST, [C-21, C-28]), prereg-v4 (Fashion-MNIST, [C-24]), prereg-v5 and v6 (deep supervision on CIFAR-10, [C-36, C-37]). A positive verdict also needs the reach condition (the arm reaches both targets in at least 80% of its seeds) and, where stated, accuracy non-inferiority (0.3 points); where the baseline had further tunings, a gain must also exceed the re-tuning shift (the largest improvement of any further tuning of the baseline over it) to count (D-019, D-023); prereg-v5 and v6 use the better tuning or the pooled tunings as the reference instead (D-038, D-039).
- **Exploratory work** is labelled as such everywhere; any exploratory lead is restated from a new pre-registered run before it is called a result (D-015). In this paper the confirmatory evidence is: [C-09] [C-21] [C-24] [C-28] [C-36] [C-37]; everything about the deep MLP, CIFAR-10 selective backward and the meeting family beyond MNIST is exploratory.
- **Compute used.** To be filled from the logs (about 116 s per MLP run and 144 s per CNN run with three workers; the CIFAR-10 confirmation of deep supervision is 240 runs plus six tunings).

## 5. Results
Status: draft | Depends on: F-009 to F-042, E-008 to E-049 | Checked: 2026-12-06

### 5.1 The meeting loss against a tuned baseline
The meeting loss needed about 36% more FLOPs than the tuned baseline to reach 97.0% and 97.5% validation accuracy, with paired-bootstrap intervals that exclude any gain [C-09]. The pre-registered outcome of the first hypothesis is "refuted". The result is conditional on the tuned configurations, AdamW and this model.

### 5.2 Other auxiliaries and controls
Deep supervision did not beat the tuned baseline at the primary targets on MNIST; its selection-level lead did not replicate [C-08]. Control F is nearly inert by construction, and the repaired control F' (exact gradient at 0.3 to 3 times the task gradient) did not change steps-to-target either [C-12]. The autoencoder auxiliary costs more than any other arm per step [C-07].

### 5.3 Deep plain network with SGD (exploratory)
In a 10-layer MLP trained with SGD with momentum, each arm tuned, the meeting loss needed 130% and 83% more FLOPs than the baseline to reach 95% and 97% and reached 97% in 6 of 10 seeds; deep supervision was within the baseline's re-tuning noise; the selective backward pass needed 43% and 47% fewer FLOPs [C-20] [C-38]. The premise of the check (backpropagation is weak in a deep plain network) was not met at the tuned settings, so the check does not say whether the meeting loss helps when backpropagation is weak [C-20].

### 5.4 Selective backward on MNIST
Confirmed. Keeping the 30% of rows with the highest loss (hyperparameters of the tuned baseline, a 100-step full-backward warm-up) needed 35% and 38% fewer FLOPs than the tuned baseline on 20 fresh paired seeds, more than any of four further re-tunings of the baseline improved on it [C-21]. Keeping 20% with no warm-up did better: 48.5% and 48.8% fewer FLOPs than the baseline [C-28], 22% and 19% fewer than the 30% arm [C-29] and 46.5% and 53.6% fewer than Selective-Backprop as released, tuned in the baseline's own protocol [C-30]; dropping the warm-up accounts for 16% and 12% of the FLOPs, about half of it the warm-up's full steps [C-31]. Selective-Backprop needed about a third fewer updates than the baseline but was not cheaper in uncached FLOPs [C-32]. Random rows at the same count needed more FLOPs than the baseline [C-33]. A fully tuned smaller batch did not reach the targets with fewer FLOPs than the tuned baseline [C-27]. These qualify the result: measured time to target on one CPU shows 2% to 11% less time for S30 and S20w0, not 33% to 49%, and no interval excludes zero [C-42] (the earlier derived per-step ratio, [C-23], is superseded), the FLOPs-to-target is flat across kept fractions 0.1 to 0.3 in an early look [C-26], and the early pilot and gradient-norm observations are exploratory [C-13] [C-14] [C-22].

### 5.5 Tuning noise and protocol lessons
Re-tuning the baseline gave a configuration that tied at selection but differed on fresh seeds [C-10]; in the oracle checks a second tuning of the baseline in relu needed 27% more steps to reach 97.0% [C-18], and a tanh baseline tuned in tanh was 18% slower than the relu one, which makes the tanh verdicts weaker than the relu ones [C-34]; rankings depend on how "reaching a target" is defined [C-11]. In the CIFAR-10 settings the two tunings of the baseline differ by 11% to 31% with the MLP and by about half with the CNN, which is as large as the gain under test [C-36] [C-37].

### 5.6 A second setting: Fashion-MNIST
The Study 2 setting does not transfer unchanged and does transfer when the kept fraction is re-tuned: with the baseline tuned on Fashion-MNIST, keeping 30% of the rows with the highest loss needed 32.2% and 37.3% fewer FLOPs than the baseline on 20 fresh paired seeds, with equal final accuracy, and 48% and 52% fewer than tuned Selective-Backprop [C-24]. The MNIST fraction of 0.2 plateaued 0.8 points lower and reached the high target in 4 of 20 seeds [C-24]. Against a tuned shallow network the gain was only 3.6% (interval including zero) and 6.1%, and a gain of 10% over it was refuted [C-24]. The hypotheses came from exploratory runs (F-033, F-035) and the confirmation is pre-registered (prereg-v4).

### 5.7 CIFAR-10: the selective pass fails, deep supervision works
Selective backward. With an MLP on flattened pixels and with a small CNN, keeping 30% or 50% of the rows by loss reached neither target in any of 10 seeds, keeping 20% from the first update collapsed to chance with the MLP, and Selective-Backprop also failed [C-39]. Random rows at the same cost beat the highest-loss rows by 15.8 and 20.8 points: the damage is done by choosing rows by loss [C-39]. This is exploratory.
Deep supervision. On 20 fresh paired seeds, with each arm tuned three times, deep supervision needed 10.7% and 13.1% fewer FLOPs than the baseline (pooled over tunings) with the MLP and 24.5% and 30.4% fewer with the CNN, reaching the targets in all of its runs and ending 0.9 and 2.0 points more accurate; against the baseline's best tuning the gains are 12% and 15% (MLP) and 7% and 12% (CNN) [C-37]. A first confirmation against the better of two tunings gave 8.3% and 10.9% on the MLP and an inconclusive 9% on the CNN (H15) [C-36]; H15 stays inconclusive as pre-registered, and the CNN's pooled figure is inflated by two weak baseline tunings [C-37]. The hypothesis was generated from exploratory runs and from the first confirmation, and the text must say so.

### 5.8 The meeting loss and the meeting network across settings
The meeting loss saved nothing in any of the five settings, and the meeting network reached the accuracy of plain networks without needing fewer FLOPs than a tuned shallow network; its backward chain did no better than a table of ten class prototypes [C-40]. Only the MNIST result is confirmatory [C-09].

### 5.9 Across the five settings
Table 1 (to be built from `docs/notes/cross-setting-summary.md`; FIG-13): rows are the three families (selective backward pass, deep supervision, meeting loss and network), columns the five settings, cells the change in FLOPs-to-target against the tuned baseline and the evidence tier. The selective pass saves FLOPs on the three MNIST-like settings and fails on both CIFAR-10 settings; deep supervision saves FLOPs on the two CIFAR-10 settings only; the meeting family saves nothing anywhere; no family saves in all five [C-41].

## 6. Analysis (mechanism)
Status: draft | Depends on: F-IDs of Stage 4, checks A, L, G0, G1, G2, B, D, C, settings 1 to 4 | Checked: 2026-12-06
- The auxiliary gradient is positively aligned with the task gradient [C-03], yet gives no gain [C-09]: the working explanation is redundancy. It is now supported by checks B and D but still an interpretation: the signal is about 0.1% of the task gradient at its tuned weight [C-15, report ch. 6 correction], no strength helps [C-17], an exact or damped inverse next to backpropagation does not help in relu, and in tanh not once the learning rate is matched [C-18], and with backpropagation cut the learned inverse is no better than a frozen random one [C-19]; the signal can carry the lower half alone in relu when its radial component is removed, but at 20% to 44% more steps, and the cut saves no FLOPs because the upper half is 13% of the network [C-35].
- Geometry of the signal: parallel and orthogonal parts, Gauss-Newton direction [C-15].
- Link to selective backward: is the meeting gradient already concentrated on the rows backprop uses? [C-16]
- Dose-response at fixed hyperparameters [C-17]; oracle direction next to backpropagation (exact gradient, damped inverse, bounded Gauss-Newton direction; relu NO HELP, tanh inconclusive) [C-18]; replacement with backpropagation cut (nothing reaches 97.5% unbounded; learned no better than random; relu collapsed) [C-19], and with a bounded target in relu (10 of 10 seeds reach 97.5%, +20% to +44% steps, +27% FLOPs for the random inverse) [C-35]. Report all verdicts as exploratory, with the tuning-noise caveat [C-34].
- Why the selective pass fails on CIFAR-10: the control with random rows separates the choice of rows from the number of rows, and the choice is what hurts [C-39]. Why it works on MNIST-like data is not tested here beyond the gradient-norm observation that the top-loss rows carry nearly all of the gradient [C-14]. The conjecture that it needs a network that fits most rows is not supported by a four-seed, untuned check with a wider CNN that fits 92% of the training rows by the end of the run (the pass still failed, with and without a warm-up, while random rows learned) [C-43]; it is not refuted either, because the fit was measured only at the end, the wider plain CNN is no stronger a classifier (66%), and no network reaching 85% was tried.
- Why deep supervision helps on CIFAR-10 and not on MNIST is not established; a regularisation reading (the companion loss helps a network that fits poorly) is a hypothesis, not a claim [C-37] [C-08].
- Ablations and variants V1 to V3 (all listed in the appendix).

## 7. Limitations
Status: draft | Checked: 2026-12-06
- Five settings, three small models (an MLP, a deep MLP, a 0.30 M parameter CNN), AdamW or SGD, 3,000 steps; CIFAR-10 networks reach only 54% and 66%. No claim is made for other datasets, larger networks or longer training [C-41].
- The CIFAR-10 failure of the selective pass, the deep-MLP result and the meeting-family results outside MNIST are exploratory (10 seeds, one tuning per arm) [C-38] [C-39] [C-40]; the confirmatory results are [C-09] [C-21] [C-24] [C-28] [C-36] [C-37].
- The selective variants on CIFAR-10 ran with the baseline's tuned hyperparameters; only the 30% variant of the MLP had its own tuning [C-39].
- The mechanism checks (C-15 to C-19) are exploratory with 3 to 10 seeds; the tanh baseline was under-tuned by about 16% in the first check and the matched follow-up has an INCONCLUSIVE rule verdict, the unbounded relu replacement collapsed and the bounded one has no tuning of its own for three of five groups, and no check isolates why the signal is redundant [C-18] [C-19] [C-34] [C-35].
- The deep-MLP check did not meet its own premise (weak backpropagation) at the tuned settings [C-20].
- Conditional on tuned configurations; two tunings of the baseline already differ noticeably on fresh seeds, by as much as the gain under test with deep supervision; the CNN pooled figure is inflated by two weak baseline tunings; three tunings per arm leave the tuning-level rank evidence at its floor [C-10] [C-37].
- FLOPs, not wall-clock: the one measured time to target (MNIST, one CPU, one thread) shows only 2% to 11% less time for the selective pass against 33% to 47% fewer FLOPs, with no interval excluding zero, and the tuned Selective-Backprop no faster than the baseline [C-42]; no time was measured in any other setting, on a GPU or for a larger model.
- Against a tuned shallow network the selective pass on Fashion-MNIST gains only 4% to 6% [C-24].
- Selective backward and deep supervision are existing ideas (Jiang et al. 2019; Lee et al. 2015); the contribution is the controlled tests and the map of where they work, not the methods.
- Hypotheses for the confirmations came from exploratory data on the same datasets (new seeds, new tunings, but the same data and networks).

## 8. Conclusion
Status: draft | Checked: 2026-12-06
Under a protocol that counts every FLOP, tunes every arm in the same way and fixes the rule in advance, the three ideas behave differently across five settings [C-41]: the target-propagation-style auxiliary loss and the meeting network save nothing anywhere [C-09] [C-40]; the selective backward pass saves a third to a half of the FLOPs where the network fits most rows (MNIST, Fashion-MNIST, a deep MLP) and fails on CIFAR-10 because loss is a poor way to choose rows there [C-21] [C-24] [C-28] [C-38] [C-39]; deep supervision, useless on MNIST, saves 7% to 30% on CIFAR-10 depending on the reference tuning [C-08] [C-37]. The protocol lessons (re-tuning noise, the definition of reaching a target, the reference tuning) are as much a result as the verdicts [C-10] [C-11] [C-36]. Open: a stronger CIFAR-10 network, wall-clock time, a meeting loss in a regime where backpropagation is weak [C-20].

## References
Use `paper/references.bib`; every entry is verified before submission.

## Appendix
- A. All hyperparameters and search ranges.
- B. All variants and arms tried, including failures (arms A to F, V1 to V3, S variants, meeting-network groups, the CIFAR-10 selective variants).
- C. Extra plots (FIG-01 to FIG-16 as they are made).
- D. Reproduction commands and code link.
