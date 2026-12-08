"""Probe of a wider CNN on CIFAR-10 (open item 1, D-042, exploratory): does the network fit most training rows, and how far does arm A get?

Trains arm A of the CIFAR-10 CNN setting (the tuned configuration t24, `configs/tuned/t24_c_base_two.yaml`) with `conv_channels` set to the
given width, keeps the trained model, and reports validation accuracy, accuracy on a fixed subset of 5,000 TRAINING rows (the fit), and the
time. Nothing is tuned; this only sizes the study.

  python scripts/probe_wide.py --channels 32 --seed 5000 --max-steps 3000 [--arm base|selective|deepsup]
"""
import argparse
import json
import pathlib
import sys
import time

import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--config", default="configs/tuned/t24_c_base_two.yaml")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    import src.train as tr
    from src.data import get_data
    cfg = yaml.safe_load(open(REPO / a.config))
    cfg.update(seed=a.seed, conv_channels=a.channels, max_steps=a.max_steps, device="cpu")
    held = {}
    real = tr.make_model
    tr.make_model = lambda c: held.setdefault("m", real(c))
    t = time.time()
    log = tr.run(cfg, "cpu")
    el = time.time() - t
    tl, vl = get_data(cfg["batch_size"], cfg["seed"], dataset=cfg["dataset"])
    sub = torch.utils.data.Subset(tl.dataset, range(5000))
    fit = tr.evaluate(held["m"], torch.utils.data.DataLoader(sub, 1000), "cpu")
    best = max(r["val_acc"] for r in log)
    out = dict(channels=a.channels, seed=a.seed, arm=cfg["arm"], steps=a.max_steps, seconds=round(el), final_val=log[-1]["val_acc"], best_val=best,
               train_fit=fit, params=sum(p.numel() for p in held["m"].parameters()),
               curve=[(r["step"], round(r["val_acc"], 4)) for r in log[::10]])
    print(json.dumps({k: v for k, v in out.items() if k != "curve"}))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
