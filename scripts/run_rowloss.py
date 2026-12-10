"""Per-row training losses of arm A on the CIFAR-10 CNN, clean and with 10% flipped labels (D-046, exploratory).

  python scripts/run_rowloss.py --part 0 --of 2        # seeds 5300-5309 x conditions C, N10; results/raw/rowloss/
  python scripts/run_rowloss.py --smoke
Training is src.train.run with the tuned configuration unchanged; the only addition is that at steps 500, 1000, ..., 3000 the loss of every
training row (eval mode, against the labels the run trains on) is recorded, through the evaluation call that the loop already makes every 50 steps.
One file per run, never overwritten (the runs resume): <cond>_s<seed>.npz with `loss` (checkpoints x 45000, float16), `steps`, `y_train`, `flipped`
(bool, all False for C) and `meta` (json: seed, condition, config, git commit, final validation accuracy, seconds).
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

SEEDS = tuple(range(5300, 5310))
CONDITIONS = {"C": 0.0, "N10": 0.10}
FLIP_SEED = 5300                       # one flip pattern for every seed
CONFIG = "configs/tuned/t24_c_base_two.yaml"
CHECK_EVERY = 10                       # evaluation calls (every 50 steps) between recordings: steps 500, 1000, ...


def row_losses(model, x, y, bs=1000):
    import torch
    import torch.nn.functional as F
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(F.cross_entropy(model(x[i:i + bs]), y[i:i + bs], reduction="none"))
    model.train()
    return torch.cat(out)


def run_one(cfg, noise):
    import torch
    import src.train as tr
    from run_sbnoise import flip_labels
    from time_to_target import preloaded_data
    data = preloaded_data(cfg)
    train = data[0]
    flipped = torch.zeros(len(train.y), dtype=torch.bool)
    if noise:
        train.y, flipped = flip_labels(train.y, noise, FLIP_SEED)
    rec, steps, calls = [], [], [0]
    real = tr.evaluate

    def hooked(model, loader, device, readout=None):
        acc = real(model, loader, device, readout)
        calls[0] += 1
        if calls[0] % CHECK_EVERY == 0:
            rec.append(row_losses(model, train.x, train.y).numpy().astype(np.float16))
            steps.append(calls[0] * cfg["eval_every"])
        return acc

    tr.evaluate = hooked
    try:
        t = time.time()
        log = tr.run(cfg, "cpu", data=data)
    finally:
        tr.evaluate = real
    return log, np.stack(rec), np.array(steps), train.y.numpy(), flipped.numpy(), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    out = pathlib.Path("/tmp/rowloss_smoke" if a.smoke else REPO / "results/raw/rowloss")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, s) for s in SEEDS for c in CONDITIONS]
    if a.smoke:
        jobs = jobs[:2]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    for i, (c, s) in enumerate(jobs):
        if i % a.of != a.part:
            continue
        path = out / f"{c}_s{s}.npz"
        if path.exists():
            continue
        cfg = yaml.safe_load(open(REPO / CONFIG))
        cfg.update(seed=s, device="cpu", stage=f"rowloss-{c}")
        if a.smoke:
            cfg["max_steps"] = 500
        log, loss, steps, y, flipped, sec = run_one(cfg, CONDITIONS[c])
        meta = dict(seed=s, condition=c, noise=CONDITIONS[c], flip_seed=FLIP_SEED, config=cfg, git_commit=commit,
                    final_val_acc=log[-1]["val_acc"], seconds=round(sec), n_flipped=int(flipped.sum()))
        np.savez_compressed(path, loss=loss, steps=steps, y_train=y.astype(np.int8), flipped=flipped, meta=json.dumps(meta))
        print(f"rowloss {c:3s} seed {s}  final {log[-1]['val_acc']:.4f}  {sec:.0f}s  checkpoints {steps.tolist()}", flush=True)


if __name__ == "__main__":
    main()
