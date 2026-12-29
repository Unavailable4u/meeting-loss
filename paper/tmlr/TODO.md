# TMLR submission: what is left

## Before any new run
- [ ] Decide the ResNet plan. Start from `docs/notes/prereg-v7.md`, with three proposed changes:
  - drop the deep-supervision arms (H21), which this paper no longer covers (about 1,220 runs become about 800);
  - add a test-set evaluation with its rule fixed in advance (v7 currently makes no test-set claim);
  - decide whether to add the exploratory model-size ladder (ResNet-8, ResNet-20, wider ResNet-20).
- [ ] Lock and tag before the first tuning run.

## Experiments
- [ ] Build and unit-test the ResNet selective backward pass (GroupNorm exact, BatchNorm approximate).
- [ ] Pilot, tunings, final runs, analysis.
- [ ] GPU time to target, runs one at a time.
- [ ] Test accuracy for the existing MNIST and Fashion-MNIST configurations.

## Paper
- [ ] Replace every red TODO in `main.tex`; rewrite the abstract and conclusion after the results.
- [ ] Check every number against the logs and every citation against the source paper.
- [ ] Rewrite in your own words where needed; confirm the AI-use statement.
- [ ] Label-noise random control: report text says +46.5%, `tab_noise.tex` says +46.7%. Recheck.
      (`main.tex` does not quote this number.)
- [ ] Anonymise the code supplement (no names, no repository link, no author metadata).
- [ ] Re-read the current TMLR author guide and submit through OpenReview.

## Build
    cd paper/tmlr && latexmk -pdf main.tex
The figure is read from `report/figures/`.
