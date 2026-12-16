"""Run the full experiment: 4 models x 4 subsets x N seeds.

Every finished run is appended to results/runs.jsonl, so the script can be
stopped and restarted without losing work (finished runs are skipped).

    python -m rul.run_all --seeds 0 1 2 --workers 2
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import torch

from .train import ROOT, train_one

RESULTS = ROOT / "results"
RUNS_FILE = RESULTS / "runs.jsonl"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
MODELS = ["mlp", "cnn", "lstm", "transformer"]


def _job(args):
    subset, model, seed = args
    torch.set_num_threads(1)
    r = train_one(subset, model, seed, verbose=False)
    print(f"done {subset} {model} seed {seed}: test RMSE {r['test_rmse']:.2f}, "
          f"score {r['test_score']:.0f}, {r['epochs_run']} epochs, {r['train_time_s']:.0f}s",
          flush=True)
    return r


def done_runs() -> set:
    if not RUNS_FILE.exists():
        return set()
    out = set()
    for line in RUNS_FILE.read_text().splitlines():
        r = json.loads(line)
        out.add((r["subset"], r["model"], r["seed"]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--subsets", nargs="+", default=SUBSETS)
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()

    RESULTS.mkdir(exist_ok=True)
    finished = done_runs()
    jobs = [(s, m, seed) for seed in a.seeds for s in a.subsets for m in a.models
            if (s, m, seed) not in finished]
    print(f"{len(jobs)} runs to do ({len(finished)} already finished)", flush=True)
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(_job, jobs):
            with RUNS_FILE.open("a") as f:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
