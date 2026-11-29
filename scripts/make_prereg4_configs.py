"""Write configs/prereg_v4/{S30,S50,S20}.yaml (arm A's Fashion-MNIST tuned config of tag t17 with the selective keys, D-034). The files must equal
src.prereg4.derive_config(name); tests/test_prereg4.py checks it. Existing files are never overwritten.

  python scripts/make_prereg4_configs.py
"""
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # run from anywhere

from src.prereg4 import DERIVED, derive_config
from src.sweep import REPO

NOTE = {
    "S30": "S at sel_frac 0.3, no warm-up, A's Fashion-MNIST hyperparameters (H11 primary, H12, H13)",
    "S50": "S at sel_frac 0.5, no warm-up (descriptive: the other fraction that worked in f2)",
    "S20": "S at sel_frac 0.2, no warm-up (descriptive: replication of the plateau of F-033)",
}

for name in DERIVED:
    path = REPO / "configs" / "prereg_v4" / f"{name}.yaml"
    want = derive_config(name)
    if path.exists():
        assert yaml.safe_load(open(path)) == want, f"{path} differs from its derivation"
        print(f"{path} exists and matches")
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# prereg-v4 (D-034): {NOTE[name]}. Derived from {'configs/tuned/t17_f_base_two.yaml'} by src/prereg4.py; do not edit.\n"
                    + yaml.safe_dump(want, sort_keys=False))
    print(f"wrote {path}")
