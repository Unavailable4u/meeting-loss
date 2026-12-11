# Stronger CIFAR-10 network: what was done, what was not, and the design for the rest

Status: written 2026-12-08 after E-051 (D-042). Type of the evidence so far: exploratory. Nothing here is pre-registered.

## What was done (sandbox, CPU only)
- Probe of a wider plain CNN (`scripts/probe_wide.py`): 16 and 32 channels reach the same validation accuracy as 8 channels (65.6% final) and fit 93% of 5,000 training rows by the end of 3,000 steps (A's hyperparameters, seed 5000).
- Four-seed test at 16 channels (`scripts/run_wide.py`, `scripts/analyze_wide.py`, E-051, F-044, C-43): the selective pass (S30) still fails (chance level in 3 of 4 seeds, no target reached), also with a 100-step warm-up (post-hoc); random rows at the same cost learn but are slower than the baseline; deep supervision needs 16% fewer FLOPs and ends 4.7 points higher.

## What was not done, and why
- A network that reaches 85% or more (a ResNet with batch normalisation, skip connections and augmentation). The reasons are in D-042: the hand-written selective backward pass (`src/selective.py`, `src/convnet.py`) covers dense, convolution, activation and flatten layers only; normalisation and skip connections need their own backward rules and tests; and the cost on two CPU cores is about 4 minutes per run at 0.58 M parameters even without normalisation.
- Tuning at the wider width. The arms use the 8-channel tunings (t24). A fair test needs its own tuning of A, B and S-variants (25 trials, two seeds each).
- Training fit early in training. The fit was only measured at the end of the run. A curve of the fit (and of the share of the gradient carried by the top-loss rows) over the first 500 steps would say whether "the network fits most rows" ever holds at the time rows are selected.

## Design for the rest (needs the researcher's go-ahead, as a new pre-registration changes the hypotheses list)
1. **Sizing and the early-fit measure (exploratory, cheap).** Run `scripts/probe_wide.py` with a hook that logs the training-row fit every 50 steps (add `--fit-every`); compare S30 and R30 on the same seeds. Question: at which step does A reach 50% training-row fit, and is S30's selected subset ever informative?
2. **Wider-CNN setting study in the existing machinery.** Add a dataset key `cifar10cnn16` (`conv_channels` 16) in `src/datasets.py`, sweep arms `cw_base`, `cw_deepsup`, `cw_sel` as in `src/sweep.py` lines ~149-155, a tag `k1` in `exploratory/setting.py` with a probe for targets (the probe suggests about 0.65 and 0.655 for A, and about 0.69 and 0.695 for B), 25-trial tunings (`python scripts/run_tuning.py ...`, tags t32-t34), 10 seeds, groups A, A2, B, S30, S30w100, R30. Cost on a machine like the one that ran setting study 4: about 150 tuning runs plus 100 evaluation runs at roughly 4 minutes each.
3. **Confirmatory test of deep supervision at the wider width (prereg-v7).** Only if step 2 shows the gain over A2 with a margin of at least 5%: three tunings per arm, pooled, 20 fresh seeds (3700 to 3719), the prereg-v6 rule (tuning-level guards). H18 would be the hypothesis; add it to `docs/HYPOTHESES.md` before any run and tag `prereg-v7` before the confirmatory runs.
4. **Selective pass: no confirmatory test.** It fails in every CIFAR-10 setting tried; a confirmatory test of a null needs a margin that a hypothesis of a *rescue* can state (for example "S30 with a warm-up reaches both targets in 8 of 10 seeds"); decide after step 1.
5. **ResNet-style network.** Only if the goal is a CIFAR-10 result at 85% or more: implement backward rules for batch normalisation and residual additions in `src/selective.py` with gradient checks against autograd (tests first), probe on a GPU if available, then repeat steps 2 and 3. Expect days, not hours.

## Commands (this repository, one machine with two cores; one process per core)
```
python scripts/run_wide.py --part 0 --of 2 &  python scripts/run_wide.py --part 1 --of 2 &    # main four groups, 16 runs, about 40 minutes
python scripts/run_wide.py --groups S30w100 --part 0 --of 2 & python scripts/run_wide.py --groups S30w100 --part 1 --of 2 &   # post-hoc group
python scripts/analyze_wide.py --out results/processed/wide_j1.csv
```
The runner is resumable (existing files are skipped) and writes one file per run under `results/raw/wide_j1/`.
**Update 2026-12-11:** item 5 (the ResNet-style network) now has a full draft plan: `docs/notes/prereg-v7.md` (D-049, proposed).
