"""Write the tuned-style config of one named trial of a finished sweep (D-048: the best beta-2 trial by late validation accuracy).

  python scripts/write_trial_config.py --tag t32 --arm c_sb --trial 9 --label c_sb09
Reads the sweep logs (results/raw/sweeps/<tag>), scores them like `analyze.py select` and writes configs/tuned/<tag>_<label>_<crossing>.yaml
with the trial's hyperparameters; never overwrites. The trial is named by the researcher, not selected here.
"""
import argparse
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.sweep import SWEEP_ROOT, DEFAULT_CROSSING, collect_sweep, tuned_config, arm_dataset
from src.datasets import dataset_targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--trial", type=int, required=True)
    ap.add_argument("--label", required=True, help="arm label of the written config (the file is <tag>_<label>_<crossing>.yaml)")
    ap.add_argument("--crossing", default=DEFAULT_CROSSING)
    ap.add_argument("--root", default=str(SWEEP_ROOT))
    ap.add_argument("--out-dir", default=str(REPO / "configs/tuned"))
    a = ap.parse_args()
    target = dataset_targets(arm_dataset(a.arm))[1]
    d = collect_sweep(a.tag, [a.arm], a.root, target, a.crossing)[a.arm]
    best = max(t["late_val"] for t in d["trials"])
    t = next((t for t in d["trials"] if t["trial"] == a.trial), None)
    if t is None:
        raise SystemExit(f"trial {a.trial} is not a complete trial of {a.arm} in {a.tag}")
    note = (f"trial t{t['trial']:02d} NAMED by the researcher (D-048, post-hoc): late validation accuracy {t['late_val']:.4f} "
            f"(the best of {len(d['trials'])} trials: {best:.4f}), score {t['score']:.0f} FLOPs ({a.crossing} crossing), "
            f"reached {t['n_reached']}/{t['n_seeds']} seeds, sweep max_steps {t['cfg']['max_steps']}")
    out = pathlib.Path(a.out_dir) / f"{a.tag}_{a.label}_{a.crossing}.yaml"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwritten")
    out.write_text(tuned_config(t["cfg"], a.tag, a.label, note, a.crossing))
    print(f"wrote {out}\n  hp {t['hp']}\n  {note}")


if __name__ == "__main__":
    main()
