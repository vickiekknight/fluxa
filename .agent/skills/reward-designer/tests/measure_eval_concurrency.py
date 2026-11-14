#!/usr/bin/env python3
"""Measure what training candidates at the same time actually gains. Uses the GPU.

Run from the skill root, on the host or inside the container (nothing else
should be training):
    python3 tests/measure_eval_concurrency.py --task reach                    # ~10 min
    python3 tests/measure_eval_concurrency.py --task lift                     # ~40 min
    python3 tests/measure_eval_concurrency.py --task lift --levels 1 2

Trains the task's human reward in N identical processes at once, at the budget
candidates get, for each N in --levels. No Gemini and no sweep state: the only
output is outputs/concurrency_test/<task>/. It answers the two things the choice
of eureka.eval_max_concurrency rests on:

  speedup    trainings per hour at N, relative to N=1. N processes each running
             N times slower gain nothing.
  same?      whether each process scores exactly what N=1 scored. All use one
             seed, so a difference means sharing the GPU changes results, and
             candidates trained at different levels are not comparable.
"""
import argparse
import os
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SKILL_ROOT / "scripts"))
from sweep_tasks import TASKS, kill_group
from task_config import load_config

STREAM_PATTERN = "isaacsim.exp.full.streaming.kit"


def relaunch_in_container(docker):
    tty = ["-i", "-t"] if sys.stdin.isatty() else []
    os.execvp("docker", ["docker", "exec", *tty, "-e", "PYTHONUNBUFFERED=1",
                         "-w", docker["shared_dir"], docker["container"], docker["python"],
                         "tests/measure_eval_concurrency.py", *sys.argv[1:]])


def stream_is_running():
    """Whether the stream is using the GPU. One paused with SIGSTOP (state T) is not."""
    pids = subprocess.run(["pgrep", "-f", STREAM_PATTERN],
                          capture_output=True, text=True).stdout.split()
    if not pids:
        return False
    states = subprocess.run(["ps", "-o", "stat=", "-p", ",".join(pids)],
                            capture_output=True, text=True).stdout.split()
    return any(not state.startswith("T") for state in states)


class GpuSampler(threading.Thread):
    """Polls nvidia-smi once a second. Reports nothing if it is unavailable."""

    def __init__(self):
        super().__init__(daemon=True)
        self.halt = threading.Event()
        self.utilization, self.memory = [], []

    def run(self):
        query = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"]
        while not self.halt.wait(1):
            try:
                util, mem = subprocess.check_output(query, text=True).split(",")
            except (OSError, subprocess.CalledProcessError, ValueError):
                return
            self.utilization.append(float(util))
            self.memory.append(float(mem))


def run_level(n, cfg, args, out_dir, python):
    """Train n identical copies at once. Returns (wall seconds, metrics per copy, GPU samples)."""
    eureka = cfg["eureka"]
    iterations = args.train_iterations or eureka["train_iterations"]
    outputs = [out_dir / f"n{n}_{i}.json" for i in range(n)]
    for path in outputs:
        path.unlink(missing_ok=True)

    procs, logs = [], []
    # Same scale as 1_eureka.py's timeout at this concurrency.
    deadline = time.time() + n * (eureka.get("eval_timeout_startup_s", 300)
                                  + eureka.get("eval_timeout_per_iteration_s", 2.0) * iterations)
    sampler = GpuSampler()
    sampler.start()
    start = time.time()
    try:
        for i, path in enumerate(outputs):
            log = open(out_dir / f"n{n}_{i}.log", "w")
            logs.append(log)
            cmd = [python, str(SKILL_ROOT / "scripts/eval_headless.py"),
                   "--task", cfg["isaac_task"],
                   "--num-envs", str(eureka["eval_num_envs"]),
                   "--train-iterations", str(iterations),
                   "--seed", str(eureka["seed"]),
                   "--output", str(path)]
            procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True))
        for proc in procs:
            proc.wait(timeout=max(deadline - time.time(), 1))
        wall = time.time() - start
    except subprocess.TimeoutExpired:
        wall = time.time() - start
        print(f"  n={n}: timed out after {wall:.0f}s")
    finally:
        # Each copy leads its own session, so a Ctrl-C here has to end them.
        for proc in procs:
            if proc.poll() is None:
                kill_group(proc)
                proc.wait()
        for log in logs:
            log.close()
        sampler.halt.set()

    metrics = []
    for path in outputs:
        try:
            metrics.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            metrics.append({"status": "no metrics"})
    return wall, metrics, sampler


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", choices=sorted(TASKS), default="lift")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3],
                        help="Concurrency levels; the first is the reference (default: 1 2 3).")
    parser.add_argument("--train-iterations", type=int, default=None,
                        help="Override the budget. Shorter is quicker, but boot time "
                             "then weighs more than it does in a real candidate.")
    args = parser.parse_args()

    cfg = load_config(SKILL_ROOT / TASKS[args.task])
    python = cfg["docker"]["python"]
    if not Path(python).exists():
        relaunch_in_container(cfg["docker"])

    out_dir = SKILL_ROOT / "outputs/concurrency_test" / args.task
    out_dir.mkdir(parents=True, exist_ok=True)

    if stream_is_running():
        print("WARNING: the streaming Isaac Sim is running and using the GPU, so these "
              "numbers include its share.")

    rows = []
    for n in args.levels:
        print(f"\n[{args.task}] {n} at once...", flush=True)
        wall, metrics, sampler = run_level(n, cfg, args, out_dir, python)
        ok = [m for m in metrics if m.get("status") == "success"]
        print(f"  {wall:.0f}s wall, {len(ok)}/{n} succeeded, success_rate "
              f"{[round(m['success_rate'], 4) for m in ok]}", flush=True)
        rows.append({"n": n, "wall": wall, "ok": ok, "failed": n - len(ok),
                     "util": statistics.mean(sampler.utilization) if sampler.utilization else None,
                     "mem": max(sampler.memory) if sampler.memory else None})

    base = rows[0]
    if not base["ok"]:
        print(f"\nThe reference level failed; see {out_dir}/n{base['n']}_0.log")
        return 1
    reference_rate = base["n"] * 3600 / base["wall"]
    reference_score = base["ok"][0]["success_rate"]

    print(f"\n{'N':>3} {'wall':>7} {'each':>7} {'trainings/h':>12} {'speedup':>8} "
          f"{'GPU %':>6} {'GPU MiB':>8} {'failed':>7}  same as N={base['n']}?")
    for row in rows:
        n = row["n"]
        rate = n * 3600 / row["wall"]
        same = (all(abs(m["success_rate"] - reference_score) < 1e-6 for m in row["ok"])
                and bool(row["ok"]))
        util = f"{row['util']:.0f}" if row["util"] is not None else "-"
        mem = f"{row['mem']:.0f}" if row["mem"] is not None else "-"
        print(f"{n:3d} {row['wall']:6.0f}s {row['wall'] / n:6.0f}s {rate:12.1f} "
              f"{rate / reference_rate:7.2f}x {util:>6} {mem:>8} {row['failed']:7d}  "
              f"{'yes' if same else 'NO'}")

    (out_dir / "summary.json").write_text(json.dumps(
        [{k: row[k] for k in ("n", "wall", "failed", "util", "mem")}
         | {"scores": [m["success_rate"] for m in row["ok"]]} for row in rows], indent=2))
    print(f"\nwrote {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
