"""Final validation accuracy (mean of last five evaluations) and paired difference from the baseline,
for the MNIST confirmatory runs. Computed after the tests; not a pre-registered criterion.
Run from the repository root: python paper/tmlr/final_accuracy.py"""
import collections, glob, json, re
import numpy as np

for d in ["prereg_v2", "prereg_v3"]:
    runs = collections.defaultdict(dict)
    for f in glob.glob(f"results/raw/{d}/*.jsonl"):
        acc = [r["val_acc"] for r in map(json.loads, open(f)) if "val_acc" in r]
        name, seed = re.match(r"\d+_(.*)_[a-z]+_s(\d+)\.jsonl", f.split("/")[-1]).groups()
        runs[name][int(seed)] = 100 * np.mean(acc[-5:])
    ref = runs["final-t1-base-two"]
    rng = np.random.default_rng(0)
    print(d)
    for name, s in sorted(runs.items()):
        assert set(s) == set(ref)
        x = np.array([s[k] - ref[k] for k in sorted(s)])
        boot = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {name:28s} acc={np.mean(list(s.values())):.2f}  diff={x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
