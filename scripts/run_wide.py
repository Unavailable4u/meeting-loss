"""Wider-CNN exploratory test on CIFAR-10 (D-042): groups A, B, S30, R30 with conv_channels 16, seeds 5000-5003, nothing tuned for the width.

Each group's configuration is the tuned configuration of setting study 4 (A, B: t24; S30 and R30: A's with the selective keys) with
`conv_channels` 16. The images are held in memory (the batches are those of the data loader, scripts/time_to_target.py). After the run the model's
accuracy on a fixed subset of 5,000 TRAINING rows (the fit) is added to the header of the log. One file per run, never overwritten.

  python scripts/run_wide.py --part 0 --of 2      # process 0 of 2 (the jobs are split by position, so two processes can run at the same time)
  python scripts/run_wide.py --smoke
Raw: results/raw/wide_j1/<group>_s<seed>.jsonl;  analysis: python scripts/analyze_wide.py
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

CHANNELS = 16
SEEDS = (5000, 5001, 5002, 5003)
BASE, DEEPSUP = "configs/tuned/t24_c_base_two.yaml", "configs/tuned/t24_c_deepsup_two.yaml"
GROUPS = {  # name -> (config file, updates)
    "A": (BASE, {}),
    "B": (DEEPSUP, {}),
    "S30": (BASE, dict(arm="selective", sel_frac=0.3, sel_warmup=0, sel_mode="top")),
    "R30": (BASE, dict(arm="selective", sel_frac=0.3, sel_warmup=0, sel_mode="random")),
    "S30w100": (BASE, dict(arm="selective", sel_frac=0.3, sel_warmup=100, sel_mode="top")),   # POST-HOC (D-042 amendment): added after S30 stayed at chance
}
MAIN = ("A", "B", "S30", "R30")


def build(name, seed, max_steps=None):
    f, upd = GROUPS[name]
    cfg = yaml.safe_load(open(REPO / f))
    cfg.update(upd, seed=seed, conv_channels=CHANNELS, device="cpu", stage=f"wide-j1-{name}")
    if max_steps:
        cfg["max_steps"] = max_steps
    return cfg


def one_run(cfg):
    import torch
    import src.train as tr
    from time_to_target import preloaded_data
    held, real = {}, tr.make_model
    tr.make_model = lambda c: held.setdefault("m", real(c))
    data = preloaded_data(cfg)
    t = time.time()
    try:
        log = tr.run(cfg, "cpu", data=data)
    finally:
        tr.make_model = real
    sec = time.time() - t
    tx, ty = data[0].x[:5000], data[0].y[:5000]
    fit = tr.evaluate(held["m"], [(tx[i:i + 1000], ty[i:i + 1000]) for i in range(0, 5000, 1000)], "cpu")
    return log, fit, sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--groups", default=None, help="default A,B,S30,R30; the post-hoc group is S30w100")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    out = REPO / ("/tmp/wide_smoke" if a.smoke else "results/raw/wide_j1")
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    groups = a.groups.split(",") if a.groups else MAIN
    jobs = [(g, s) for s in SEEDS for g in groups]           # seed-major: each seed's groups finish together
    if a.smoke:
        jobs = [("A", 1), ("S30", 1)]
    for i, (g, s) in enumerate(jobs):
        if i % a.of != a.part:
            continue
        path = out / f"{g}_s{s}.jsonl"
        if path.exists():
            continue
        cfg = build(g, s, 100 if a.smoke else None)
        log, fit, sec = one_run(cfg)
        hdr = dict(_header=True, group=g, seed=s, config=cfg, git_commit=commit, cpu=cpu, train_fit=fit, seconds=round(sec),
                   torch=torch.__version__)
        with open(path, "w") as f:
            f.write(json.dumps(hdr) + "\n")
            for r in log:
                f.write(json.dumps(r) + "\n")
        print(f"{g:4s} seed {s}  final val {log[-1]['val_acc']:.4f}  fit {fit:.3f}  {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
