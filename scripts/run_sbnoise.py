"""Two exploratory checks (D-044): Selective-Backprop's percentile rule on the CIFAR-10 CNN, and label noise on MNIST.

  python scripts/run_sbnoise.py cnn   --part 0 --of 2     # groups A, SB2, SB1; seeds 5100-5103; results/raw/sb_cnn/
  python scripts/run_sbnoise.py noise --part 0 --of 2     # groups A, S30, R30 x noise 0, 0.2; seeds 5200-5203; results/raw/noise_mnist/
  python scripts/run_sbnoise.py cnn --smoke
One file per run, never overwritten (the runs resume). Images are held in memory (the batches are the data loader's, scripts/time_to_target.py).
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

CNN_SEEDS, NOISE_SEEDS = (5100, 5101, 5102, 5103), (5200, 5201, 5202, 5203)
CNN_GROUPS = {"A": ("configs/tuned/t24_c_base_two.yaml", {}),
              "SB2": ("configs/tuned/t24_c_base_two.yaml", dict(arm="sb", sb_beta=2.0, sb_history=1024)),
              "SB1": ("configs/tuned/t24_c_base_two.yaml", dict(arm="sb", sb_beta=1.0, sb_history=1024))}
NOISE_GROUPS = {"A": ("configs/tuned/t1_base_two.yaml", {}),
                "S30": ("configs/prereg_v3/S30.yaml", {}),
                "R30": ("configs/prereg_v3/S30.yaml", dict(sel_mode="random"))}
NOISE_LEVELS = (0.0, 0.2)


def flip_labels(y, p, seed, n_cls=10):
    """Training labels: with probability p replaced by a uniformly drawn OTHER class (drawn once, seeded)."""
    import torch
    g = torch.Generator().manual_seed(7_000_003 + seed)
    flip = torch.rand(len(y), generator=g) < p
    other = (y + torch.randint(1, n_cls, (len(y),), generator=g)) % n_cls
    return torch.where(flip, other, y), flip


def run_one(kind, group, cfg, noise):
    import src.sb as sb
    import src.train as tr
    from time_to_target import preloaded_data
    data = preloaded_data(cfg)
    n_flipped = 0
    if noise:
        data[0].y, flip = flip_labels(data[0].y, noise, cfg["seed"])
        n_flipped = int(flip.sum())
    t = time.time()
    if cfg["arm"] == "sb":
        from src.convnet import ConvNet
        real = sb.MeetNet
        sb.MeetNet = lambda arm, act, d_in: ConvNet(arm="base", channels=cfg.get("conv_channels", 8), act=act)
        try:
            log = sb.run_sb(cfg, "cpu", data=data)
        finally:
            sb.MeetNet = real
    else:
        log = tr.run(cfg, "cpu", data=data)
    return log, n_flipped, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["cnn", "noise"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    if a.kind == "cnn":
        jobs = [(g, s, 0.0) for s in CNN_SEEDS for g in CNN_GROUPS]
        table, raw = CNN_GROUPS, "results/raw/sb_cnn"
    else:
        jobs = [(g, s, p) for s in NOISE_SEEDS for p in NOISE_LEVELS for g in NOISE_GROUPS]
        table, raw = NOISE_GROUPS, "results/raw/noise_mnist"
    out = pathlib.Path("/tmp/sbnoise_smoke" if a.smoke else REPO / raw)
    out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        jobs = jobs[:2]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    for i, (g, s, p) in enumerate(jobs):
        if i % a.of != a.part:
            continue
        path = out / f"{g}_n{p}_s{s}.jsonl"
        if path.exists():
            continue
        f, upd = table[g]
        cfg = yaml.safe_load(open(REPO / f))
        cfg.update(upd, seed=s, device="cpu", stage=f"{a.kind}-{g}")
        if a.smoke:
            cfg["max_steps"] = 100
        log, nflip, sec = run_one(a.kind, g, cfg, p)
        hdr = dict(_header=True, group=g, seed=s, noise=p, n_flipped=nflip, config=cfg, git_commit=commit, seconds=round(sec))
        with open(path, "w") as fh:
            fh.write(json.dumps(hdr) + "\n")
            for r in log:
                fh.write(json.dumps(r) + "\n")
        print(f"{a.kind} {g:4s} noise {p} seed {s}  final {log[-1]['val_acc']:.4f}  {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
