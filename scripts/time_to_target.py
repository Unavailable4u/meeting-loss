"""Wall-clock time to target (open item 2 of docs/notes/cross-setting-summary.md; D-041, exploratory).

Runs whole training runs of the MNIST arms A1, S30, S20w0 and the tuned Selective-Backprop (SBT) at their tuned or derived
configurations, ONE run at a time on an otherwise idle machine, and reads from each run's own log the elapsed TRAINING time at
the evaluation where the run reaches each target under the crossing rule `two` (misses are charged the whole run, as for FLOPs).
Time is measured, not derived from a time per step. Evaluation time (the validation passes) is measured and subtracted; the time
of the data loader, the top-k selection and the row gather is inside the training time. FLOPs-to-target comes from the same run,
so the time ratio and the FLOPs ratio of one arm are read on identical runs.

Seeds are alternated by arm within each seed (order rotated per seed) so that drift in machine speed does not favour an arm.

  python scripts/time_to_target.py --threads 1 --seeds 4000-4009            # the one-thread reading (the verdict)
  python scripts/time_to_target.py --threads 2 --seeds 4000-4004            # descriptive second reading
  python scripts/time_to_target.py --smoke                                  # 2 short runs on synthetic-free MNIST, a minute
Raw: results/raw/timing_w1/<threads>t/*.jsonl (one file per run; header with hardware and versions).
"""
import argparse
import hashlib
import json
import pathlib
import platform
import subprocess
import sys
import time

import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ARMS = {  # name -> config file (A1 and SBT are the tuned configs of prereg-v3; S30 and S20w0 are derived from A1, src/prereg3.py)
    "A1": "configs/tuned/t1_base_two.yaml",
    "S30": "configs/prereg_v3/S30.yaml",
    "S20w0": "configs/prereg_v3/S20w0.yaml",
    "SBT": "configs/tuned/t11_sb_two.yaml",
}


def parse_seeds(s):
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


class PreloadedLoader:
    """The training or validation loader of src/data.py with the images already transformed and held as tensors (D-041, reading 2).

    The batches are the same as the DataLoader's: one `torch.randperm(n, generator)` per epoch from a generator seeded as in
    `get_data` (what RandomSampler does), cut into full batches (drop_last) for training; consecutive slices for validation."""

    def __init__(self, x, y, batch_size, seed=None):
        import torch
        self.x, self.y, self.bs, self.n = x, y, batch_size, len(x)
        self.train = seed is not None
        self.g = torch.Generator().manual_seed(seed) if self.train else None

    def __len__(self):
        return self.n // self.bs if self.train else -(-self.n // self.bs)

    def __iter__(self):
        import torch
        if self.train:
            torch.empty((), dtype=torch.int64).random_(generator=self.g)       # DataLoader draws its base seed from the generator first
            perm = torch.randperm(self.n, generator=self.g)
            for i in range(self.n // self.bs):
                idx = perm[i * self.bs:(i + 1) * self.bs]
                yield self.x[idx], self.y[idx]
            torch.randperm(self.n, generator=self.g)                           # RandomSampler's (empty) remainder draw, run at the end of an epoch
        else:
            for i in range(0, self.n, self.bs):
                yield self.x[i:i + self.bs], self.y[i:i + self.bs]


def preloaded_data(cfg):
    from src.data import get_data
    import torch
    tl, vl = get_data(cfg["batch_size"], cfg["seed"], **({"dataset": cfg["dataset"]} if "dataset" in cfg else {}))
    def stack(ds):
        xs, ys = zip(*[ds[i] for i in range(len(ds))])
        return torch.stack(xs), torch.tensor(ys)
    tx, ty = stack(tl.dataset)
    vx, vy = stack(vl.dataset)
    return PreloadedLoader(tx, ty, cfg["batch_size"], cfg["seed"]), PreloadedLoader(vx, vy, 1000)


def timed_run(cfg, data=None):
    """src.train.run with the evaluation passes timed; returns the log rows with `train_time` (seconds without evaluation)."""
    import torch
    import src.sb as sb
    import src.train as tr
    real_eval, durs = tr.evaluate, []

    def timed_eval(*a, **k):
        t = time.perf_counter()
        out = real_eval(*a, **k)
        durs.append(time.perf_counter() - t)
        return out

    tr.evaluate = sb.evaluate = timed_eval
    try:
        log = tr.run(cfg, "cpu", data=data)
    finally:
        tr.evaluate = sb.evaluate = real_eval
    assert len(durs) == len(log), "one evaluation pass per logged row expected"
    done = 0.0
    for row, d in zip(log, durs):          # `time` of a row is read before that row's own evaluation
        row["train_time"] = row["time"] - done
        done += d
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seeds", default="4000-4009")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default="results/raw/timing_w1")
    ap.add_argument("--max-steps", type=int, default=None, help="shorten the runs (smoke tests only)")
    ap.add_argument("--preload", action="store_true", help="reading 2: images already transformed and held in memory (D-041, added after the first result)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    arms, seeds = a.arms.split(","), parse_seeds(a.seeds)
    if a.smoke:
        arms, seeds, a.max_steps, a.out = ["A1", "S20w0"], [1], 200, "/tmp/timing_smoke"
    out = REPO / a.out / f"{a.threads}t{'_preload' if a.preload else ''}"
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "configs"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    for si, seed in enumerate(seeds):
        order = arms[si % len(arms):] + arms[:si % len(arms)]       # rotate the order per seed
        for name in order:
            path = out / f"{name}_s{seed}.jsonl"
            if path.exists():
                continue                                             # resumable; raw files are never overwritten
            first = sorted(out.glob("*.jsonl"))
            if first:                                                # one machine for the whole set: a sandbox can be moved to another host
                ref_cpu = json.loads(open(first[0]).readline())["cpu"]
                if ref_cpu != cpu:
                    sys.exit(f"the machine changed ({ref_cpu!r} in {first[0].name}, {cpu!r} now): move the old files aside and start the set again")
            cfg = yaml.safe_load(open(REPO / ARMS[name]))
            cfg.update(seed=seed, device="cpu", stage=f"timing-w1-{name}")
            if a.max_steps:
                cfg["max_steps"] = a.max_steps
            t = time.perf_counter()
            log = timed_run(cfg, preloaded_data(cfg) if a.preload else None)
            hdr = dict(_header=True, arm_name=name, seed=seed, threads=a.threads, preload=a.preload, config=cfg,
                       config_hash=hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10],
                       git_commit=commit, git_dirty_src_configs=dirty, cpu=cpu, logical_cpus=__import__("os").cpu_count(),
                       torch=torch.__version__, python=platform.python_version(), wall_total_s=time.perf_counter() - t)
            with open(path, "w") as f:
                f.write(json.dumps(hdr) + "\n")
                for r in log:
                    f.write(json.dumps(r) + "\n")
            print(f"{name:6s} seed {seed} {a.threads}t  final {log[-1]['val_acc']:.4f}  train {log[-1]['train_time']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
