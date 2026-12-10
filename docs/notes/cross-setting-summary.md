# Cross-setting summary and claim scope (written 2026-12-06, after prereg-v6)

Purpose: one place that says, for every method family and every setting we ran, what was found, how strong the evidence is, and therefore what the paper may claim. It decides nothing new and runs nothing. Every number is copied from a finding (`docs/FINDINGS.md`) and the paper claims cite those findings through `paper/CLAIMS.md`. If this note and a finding disagree, the finding wins.

## 1. The settings

| Setting | Network | Optimiser | Data | Targets (validation accuracy) | Accuracy of arm A | Studies |
|---|---|---|---|---|---|---|
| MNIST, shallow MLP | 784-256-128-256-10 | AdamW | MNIST | 0.970 / 0.975 | 0.980 | Studies 1 to 3, prereg-v1 to v3 |
| Fashion-MNIST | same | AdamW | Fashion-MNIST | 0.885 / 0.890 | 0.896 | setting study 1, 2; prereg-v4 |
| Deep MLP with SGD | 10 layers, width 128 | SGD, momentum 0.9 | MNIST | 0.95 / 0.97 | 0.973 | check C |
| CIFAR-10 pixels | 3072-256-128-256-10 | AdamW | CIFAR-10 flattened | 0.530 / 0.535 | 0.54 | setting study 3, 3b; prereg-v5, v6 |
| CIFAR-10 small CNN | 3 conv layers (8, 16, 32 channels), 0.30 M parameters | AdamW | CIFAR-10 images | 0.630 / 0.635 | 0.63 | setting study 4; prereg-v5, v6 |

Common to all: 3,000 steps, batch 128, FLOPs counted by `src/flops.py` (backward pass of the selected rows only, uncached count for Selective-Backprop), a tuned baseline per setting (25 trials on 2 selection seeds), reaching a target means two consecutive evaluations at or above it, a miss is charged the whole run, paired bootstrap over seeds. Targets come from a probe run of the baseline (`configs/datasets/*_targets.json`).

## 2. Verdicts by method family and setting

Percentages are the change in mean FLOPs-to-target against the tuned baseline A (negative is cheaper), at the low and the high target. Evidence tier: **C** confirmatory (pre-registered, locked by tag, fresh seeds), **E** exploratory (hypothesis-generating, 10 seeds, one tuning per arm).

| Family | MNIST | Fashion-MNIST | Deep MLP, SGD | CIFAR-10 pixels | CIFAR-10 CNN |
|---|---|---|---|---|---|
| **Selective backward pass** (top-loss rows only) | **works** C: S20 -35% / -38% (30% rows, warm-up, C-21), -48.5% / -48.8% (20% rows, no warm-up, C-28) | **works at 0.3** C: S30 -32% / -37% (F-036); 0.2 fails (E) | **works** E: S30 -43% / -47% (F-037) | **fails** E: 0 of 10 seeds reach either target at 0.3 and 0.5, S20 collapses to chance (F-038, F-039) | **fails** E: 0 of 10 seeds reach either target (F-040) |
| Random rows, same cost | worse than top-loss (C-33, C) | worse than top-loss (E, F-035) | not run | 15.8 points *better* than top-loss rows (E, F-039) | 20.8 points *better* than top-loss rows (E, F-040) |
| Selective-Backprop (released algorithm, tuned) | no FLOPs gain (C-32) | +31% to +34% FLOPs (E, F-033) | not run | fails to reach (E) | not run |
| **Meeting loss D** (learned inverse) | +36% C (C-09), no help | +36% / +24% E (F-034) | +130% / +83% E (F-037) | +3% / -3%, no effect E (F-038) | fails to reach E (F-040) |
| **Meeting network M** (forward chain + backward chain) | never beats a shallow network E (F-032) | equals shallow net's accuracy at +7% to +14% FLOPs E (F-034) | -34% / -27% against A, no shallow control E (F-037) | fails to reach E (F-038) | not run |
| **Deep supervision B** | **refuted** C (H6, C-08): no gain | no effect E (F-034): +4% / -3% | inside the re-tuning noise E (F-037): -13% / -8% | **works** C: -10.7% / -13.1% pooled over 3 tunings per arm (C-37); -12% / -15% best against best | **works** C: -24.5% / -30.4% pooled; -7% / -12% best against best (C-37) |

What the table shows, in order of strength:

1. **Deep supervision is the only family with a confirmed gain beyond MNIST-like data, and it is confirmed only on the two CIFAR-10 settings** (H14, H16, H17 supported; H15 inconclusive as pre-registered). The gain is modest (best against best 12% to 15% on the MLP and 7% to 12% on the CNN), on weak networks (54% and 66% accuracy) and sensitive to which tuning of the baseline is the reference. It is refuted on MNIST (H6).
2. **The selective backward pass saves FLOPs on MNIST-like data and fails on CIFAR-10.** (Top-k fails by collapse; Selective-Backprop's percentile rule, untuned, degrades gracefully on the small CIFAR-10 CNN but saves nothing: C-44. Label noise of 20% removes the saving on MNIST without a collapse.) It works on MNIST (confirmed), on Fashion-MNIST (confirmed at kept fraction 0.3, with the fraction a setting to tune: 0.2 on MNIST, 0.3 on Fashion-MNIST) and on a deep MLP with SGD (exploratory). It fails on CIFAR-10 pixels in both an MLP and a small CNN (exploratory, 0 of 10 seeds reach any target). The cause on CIFAR-10 is the choice of rows by loss, not the number of rows: random rows at the same cost beat top-loss rows by 15.8 and 20.8 points. The conjecture that it needs a network that fits most rows was checked once (2026-12-08, E-051, exploratory, 4 seeds, untuned): a 16-channel CNN that fits 92% of the training rows by the end of the run (but is not a stronger classifier: 66%) failed in the same way, with and without a warm-up, while random rows learned (C-43). It is **not supported, not refuted**: the fit was measured only at the end, and no network reaching 85% was tried.
3. **The meeting loss and the meeting network never saved FLOPs in any setting.** The meeting loss (Study 1) is refuted on MNIST by a confirmatory test and shows no gain or a loss in all four other settings (all exploratory). The meeting network (Study 1b) reaches the accuracy of a plain shallow network and never beats it on FLOPs; its backward chain adds nothing over a table of ten class prototypes. The deep-MLP saving of M against A (-34% / -27%) is not evidence for the mechanism: there is no shallow control and the node is the equal-cost one.
4. **Tuning matters more than most gaps.** Two tunings of the same baseline that tied at selection differed by up to 34% on fresh seeds (MNIST, C-10), by 11% to 31% on CIFAR-10 pixels and by 46% to 57% on the CNN. Re-tuning shifts of A were 7% to 20% in the CIFAR settings. Any gain under about 10% in this project must be read against that.
5. **A smaller network is the honest competitor.** On Fashion-MNIST S30 beats the tuned shallow network by only 4% to 6% (H12, a 10% gain, refuted); on MNIST the shallow network saves 30% against A at the same accuracy (F-032), which is how the meeting network's saving arises.

## 3. Claim scope

What the paper may say, and the wording limits. Each line gives the claim ID in `paper/CLAIMS.md`.

| Claim | Scope that may be claimed | Must also say |
|---|---|---|
| Selective backward saves FLOPs (C-21, C-28 to C-31 on MNIST; C-24 on Fashion-MNIST) | Confirmed on MNIST and on Fashion-MNIST, with the kept fraction tuned per dataset; against the tuned baseline and against Selective-Backprop (uncached count) | FLOPs, not wall-clock time (C-23: 0.83 of the baseline's time per step at one thread against 0.61 of its FLOPs); against a tuned shallow network the Fashion-MNIST gain is 4% to 6%; the MNIST comparison with the shallow network was not pre-registered |
| Selective backward in a deep MLP with SGD (C-38) | One depth (10), one tuning per arm, exploratory | The weak-backprop premise was not met at the tuned settings (gradient-norm ratio 3 to 4, DR-030) |
| Selective backward fails on CIFAR-10 (C-39) | Pixels with an MLP and images with a small CNN, A's hyperparameters for the variants, exploratory | Random rows beat top-loss rows; the cause "needs a network that fits most rows" is a hypothesis (a wider CNN with a final fit of 92% failed too, C-43) |
| Meeting family gives no saving (C-09, C-17 to C-19, C-35, C-40) | Confirmatory on MNIST (C-09); exploratory in the other four settings | A claim of "no effect" is bounded by the tuning noise (16% to 27% on MNIST); the learned inverse may be too weak and the oracle variants were tested only on MNIST |
| Deep supervision on CIFAR-10 (C-36, C-37) | Confirmatory, three tunings per arm, 20 fresh paired seeds per setting, targets 0.53 / 0.535 and 0.63 / 0.635 | Weak networks; the conservative figure is best against best (12% to 15%, 7% to 12%); the CNN pooled figure is inflated by two weak baseline tunings; refuted on MNIST (C-08) |
| Setting dependence (C-41) | Which family works depends on the dataset and the network: three families, five settings, no family works in all | A statement about these five settings only; no claim about other datasets, larger networks, other optimisers or wall-clock time |

Not claimed anywhere: a new method, a speed-up in time, a gain with a strong network, generality beyond these settings, a mechanism for why deep supervision helps on CIFAR-10 (a regularisation reading is a hypothesis), and a mechanism for why loss selection fails on CIFAR-10.

## 4. What stays open

1. A stronger CIFAR-10 network (a ResNet-style model reaching 85% or more) would test the conjecture that selective backward needs a model that fits most rows. A wider plain CNN was tried instead (C-43): it fits 92% of the rows at the end but is not stronger, and the pass still failed. The ResNet-style network is untested; it needs a hand-written selective backward for normalisation and skip connections, a new setting and a new pre-registration (design: `docs/notes/setting-cifar-wide.md`).
2. Selective backward with a tuned fraction and a mixed rule (loss-selected plus random rows) on CIFAR-10: untested, a lead from F-039.
3. Wall-clock time: measured on MNIST only (C-42, E-050): the FLOPs saving of S30 and S20w0 gives -2% to -11% in time to target, none clearly nonzero, on one CPU; no GPU, no other setting. [Updated 2026-12-07; before: derived per-step ratios only, C-23.]
4. The meeting loss where backprop is weak: check C did not test its own premise (F-037), and a relu-only re-tune at depth 10 would.
5. A literature check for novelty of deep supervision on CIFAR-10 FLOPs-to-target (not needed for the claim as worded: DSN is background, C-05).
6. Deep supervision tunability (B's tunings are more alike than A's on the CNN): a hypothesis from F-042.
