"""Power check for prereg-v5 (D-038), run on the exploratory 10-seed logs of g1 and h1 (E-044, E-047) before the plan was fixed.

  python scripts/prereg5_power.py                  # prints P(supported) and P(refuted) of B against A2 at N seeds and margin 5%

Resamples the 10 seeds (pairs kept) up to N, applies the margin rule of D-019 at the targets of the dataset (97.5% intervals, no shift; the reach and
accuracy conditions are not simulated, B reached 10 of 10 in both settings), and counts the verdicts over 300 draws. The effect is taken as the observed
one, which is selected and probably optimistic: read the numbers as an upper bound. Exploratory; decides nothing.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # run from anywhere

from exploratory import setting as st
from src.sweep import REPO, margin_verdict, paired_pct_change

ALPHA, MARGINS, SIZES, NSIM = 0.05 / 2, (3.0, 5.0, 8.0), (10, 20, 30, 40), 300


def load(tag, names):
    specs = {s["name"]: s for s in st.group_specs(tag)}
    return {n: st.load_group(REPO / "results" / "raw" / "setting" / tag, tag, specs[n]) for n in names}, st.targets_of(tag)


def main():
    rng = np.random.default_rng(1)
    for tag in ("g1", "h1"):
        sc, targets = load(tag, ["A", "A2", "B"])
        print(f"== {tag}, targets {targets}")
        ref = {t: np.array(sc["A2"]["flops"][t]) for t in targets}
        grp = {t: np.array(sc["B"]["flops"][t]) for t in targets}
        for t in targets:
            print(f"  {t}: mean GFLOPs A2 {ref[t].mean() / 1e9:.0f}, B {grp[t].mean() / 1e9:.0f} (ratio {grp[t].mean() / ref[t].mean():.3f}), "
                  f"A {np.mean(sc['A']['flops'][t]) / 1e9:.0f}")
        for margin in MARGINS:
            for n in SIZES:
                sup = refu = 0
                for _ in range(NSIM):
                    idx = rng.integers(0, len(ref[targets[0]]), size=n)
                    v = [margin_verdict(*paired_pct_change(ref[t][idx], grp[t][idx], n_boot=1000, alpha=ALPHA, seed=0), margin) for t in targets]
                    sup += all(x == "supported" for x in v)
                    refu += all(x == "refuted" for x in v)
                print(f"  margin {margin:.0f}%, N {n}: P(supported) {sup / NSIM:.2f}, P(refuted) {refu / NSIM:.2f}")


if __name__ == "__main__":
    main()
