#!/usr/bin/env python3
"""Sweep Eureka over Franka tasks and plot each task's Figure 5.

    python3 scripts/sweep_tasks.py --dry-run                     # plan + time estimate only
    python3 scripts/sweep_tasks.py --baseline-only               # human reward only (calibrate)
    python3 scripts/sweep_tasks.py --tasks lift drawer --runs 2 --iterations 5 --num-samples 8
    python3 scripts/sweep_tasks.py --sweep-dir outputs/sweeps/2026-10-25_1530   # resume

Run from the skill root, on the host or inside the container. On the host it
re-launches itself inside the container with `docker exec`, because Stage 1
(google-genai, wandb) and the plot (matplotlib) only have their dependencies in
Isaac Sim's Python.

Pause the streaming Isaac Sim first, because it slows training by using the GPU.
This script neither pauses it nor checks that it is paused:
    docker exec fluxa-isaacsim-container pkill -STOP -f isaacsim.exp.full.streaming.kit
Resume with -CONT in place of -STOP. Do not kill it: it runs under the container's
main process, so that stops the container and anything running in it.

For each task, under <sweep-dir>/<task>/:
  1. human_metrics.json   eval_headless.py with Isaac Lab's own reward, at the
                          same budget as every Eureka candidate. It is the
                          figure's "Human" line, and the check that the budget
                          can learn the task at all: if the human reward scores
                          ~0, so will every candidate, and the figure is noise.
  2. candidates/[run<r>/] 1_eureka.py --out-dir <task> --skip-final-train
  3. figure5_evolution.png  plot_evolution.py over every restart (mean +- std)
then <sweep-dir>/summary.md and summary.json across tasks.

Resuming with --sweep-dir skips a human baseline that already succeeded and a
search that already finished (its search_done marker, written only once every
restart reached its last iteration); figures and the summary are always rebuilt.
"""
import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
from task_config import load_config
from summarize_run import load_candidates
from plot_evolution import cumulative_best

# Short name -> config, relative to the skill root. Every Franka task in Isaac
# Lab that has an RSL-RL config and a manager-based env (the reward is swapped
# by replacing env_cfg.rewards). Stack has no RL reward or PPO config -- it is
# an imitation-learning task -- and the Factory / AutoMate / Franka-Cabinet
# direct envs compute reward inside the env class, so neither fits.
TASKS = {
    "reach": "cfg/reach.yaml",
    "lift": "cfg/tasks/lift.yaml",
    "drawer": "cfg/tasks/drawer.yaml",
    "reach_osc": "cfg/tasks/reach_osc.yaml",
}

# What runs without --tasks. reach_osc is left out: with the curriculum off
# (as it must be for a fair human baseline) its hand-written reward scored
# 0.006 at reach's budget, against 0.489 with the curriculum. It is the same
# task as reach with a different controller, so it adds the least to the sweep.
DEFAULT_TASKS = ["reach", "lift", "drawer"]


def relaunch_in_container():
    """Re-run this command inside the Isaac Sim container, from the skill root."""
    docker = load_config(SKILL_ROOT / "cfg/reach.yaml")["docker"]
    # -t only with a terminal: it is what makes Ctrl-C reach the sweep rather
    # than leaving it running in the container after docker exec returns.
    tty = ["-i", "-t"] if sys.stdin.isatty() else []
    cmd = (["docker", "exec", *tty, "-e", "PYTHONUNBUFFERED=1",
            "-w", docker["shared_dir"], docker["container"], docker["python"],
            "scripts/sweep_tasks.py", *sys.argv[1:]])
    print(f"[sweep] host side: re-launching inside {docker['container']}")
    os.execvp("docker", cmd)


def run_logged(cmd, log_path, timeout=None):
    """Run cmd from the skill root, streaming its output to the terminal and a log."""
    with open(log_path, "w") as log:
        # Its own session, so one killpg takes down cmd and everything under it:
        # /isaac-sim/python.sh, the python it wraps, and 1_eureka.py's evals.
        # proc.kill() reached only the bash wrapper and orphaned the rest.
        proc = subprocess.Popen(cmd, cwd=SKILL_ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                start_new_session=True)
        # A watchdog rather than a check per output line: a hung Isaac Sim
        # (simulation_app.close() after an exception) prints nothing at all.
        watchdog = threading.Timer(timeout, kill_group, (proc,)) if timeout else None
        if watchdog:
            watchdog.start()
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
            return proc.wait()
        finally:
            if watchdog:
                watchdog.cancel()
            # Out of its session, cmd no longer gets the terminal's Ctrl-C, so
            # an interrupt (or any error) here has to take it down explicitly.
            if proc.poll() is None:
                kill_group(proc)
                proc.wait()


def kill_group(proc):
    """SIGKILL proc's whole process group (it leads one: start_new_session)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def human_baseline(cfg, task_dir, python, dry_run):
    """Train Isaac Lab's hand-written reward at the candidates' budget."""
    out = task_dir / "human_metrics.json"
    existing = read_json(out)
    if existing and existing.get("status") == "success":
        print(f"[sweep] human baseline already done: success_rate="
              f"{existing['success_rate']:.4f}")
        return existing

    eureka = cfg["eureka"]
    cmd = [python, str(SCRIPTS_DIR / "eval_headless.py"),
           "--task", cfg["isaac_task"],
           "--num-envs", str(eureka["eval_num_envs"]),
           "--train-iterations", str(eureka["train_iterations"]),
           "--seed", str(eureka["seed"]),
           "--output", str(out)]
    if eureka.get("success_threshold") is not None:
        cmd += ["--success-threshold", str(eureka["success_threshold"])]
    print(f"[sweep] human baseline: {' '.join(cmd[1:])}")
    if dry_run:
        return None

    timeout = (eureka.get("eval_timeout_startup_s", 300)
               + eureka.get("eval_timeout_per_iteration_s", 2.0) * eureka["train_iterations"])
    returncode = run_logged(cmd, task_dir / "human.log", timeout=timeout)
    metrics = read_json(out)
    if not metrics or metrics.get("status") != "success":
        print(f"[sweep] human baseline FAILED (exit {returncode}, "
              f"status={metrics.get('status') if metrics else 'no metrics'}); "
              f"see {task_dir / 'human.log'}")
        return metrics
    print(f"[sweep] human baseline: success_rate={metrics['success_rate']:.4f}  "
          f"episode_success_rate={metrics.get('episode_success_rate', 0):.4f}  "
          f"({metrics.get('train_duration_seconds', 0):.0f}s training)")
    if metrics["success_rate"] < 0.05:
        print("[sweep] WARNING: the human reward barely learns this task at this "
              "budget. Raise eureka.train_iterations / eval_num_envs in the task "
              "config before trusting this task's figure.")
    return metrics


def search_complete(task_dir, runs, iterations):
    """Whether every restart has results from its last iteration."""
    base = task_dir / "candidates"
    restarts = [base / f"run{r}" for r in range(runs)] if runs > 1 else [base]
    return all(any(d.glob(f"iter{iterations - 1}_k*_metrics.json")) for d in restarts)


def eureka_search(config_rel, task_dir, python, overrides, dry_run, runs, iterations):
    """One 1_eureka.py invocation: every restart, no final training."""
    done = task_dir / "search_done"
    if done.exists():
        print(f"[sweep] search already done ({done})")
        return True

    cmd = [python, "scripts/1_eureka.py", "--config", config_rel,
           "--out-dir", str(task_dir.relative_to(SKILL_ROOT)), "--skip-final-train"]
    for flag, value in overrides.items():
        if value is not None:
            cmd += [flag, str(value)]
    print(f"[sweep] eureka: {' '.join(cmd[1:])}")
    if dry_run:
        return False

    returncode = run_logged(cmd, task_dir / "eureka.log")
    if returncode != 0:
        print(f"[sweep] eureka search exited {returncode}; see {task_dir / 'eureka.log'}")
        return False
    # 1_eureka.py exits 0 even if every Gemini call failed, for instance when the
    # credits run out, and the marker would make every later resume skip this task.
    if not search_complete(task_dir, runs, iterations):
        print(f"[sweep] INCOMPLETE: not every restart reached iteration {iterations}, so "
              f"this search is not marked done. See {task_dir / 'eureka.log'}. When "
              f"rerunning, use --first-run to keep restarts that did finish; otherwise "
              f"they are overwritten.")
        return False
    done.write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    return True


def run_dirs(task_dir):
    """Candidates directory of each restart: candidates/run<r>/, or candidates/."""
    base = task_dir / "candidates"
    restarts = sorted(base.glob("run*"), key=lambda p: int(p.name[3:]) if p.name[3:].isdigit() else 0)
    restarts = [d for d in restarts if d.is_dir() and load_candidates(str(d))]
    if restarts:
        return restarts
    return [base] if base.is_dir() and load_candidates(str(base)) else []


def plot(cfg, task_dir, dirs, human, python):
    figure = task_dir / "figure5_evolution.png"
    cmd = [python, str(SCRIPTS_DIR / "plot_evolution.py"),
           "--title", cfg.get("plot_title", cfg["task_name"]), "--out", str(figure)]
    for directory in dirs:
        cmd += ["--run", str(directory)]
    if human and human.get("status") == "success":
        cmd += ["--human", str(task_dir / "human_metrics.json")]
    returncode = run_logged(cmd, task_dir / "plot.log")
    return figure if returncode == 0 and figure.exists() else None


def task_summary(name, cfg, task_dir, dirs, human, figure):
    """Headline numbers for one task, from the files the run left behind."""
    curves, best = [], None
    executed = total = 0
    for directory in dirs:
        candidates = load_candidates(str(directory))
        total += len(candidates)
        for row in candidates:
            if row[3].get("status") == "success":
                executed += 1
                if best is None or row[3].get("success_rate", 0) > best[1]:
                    best = (str(directory / f"{row[2]}_reward.py"), row[3].get("success_rate", 0))
        curves.append(cumulative_best(candidates))

    finals = [c[-1] for c in curves if c and c[-1] is not None]
    firsts = [c[0] for c in curves if c and c[0] is not None]
    eureka = cfg["eureka"]
    return {
        "task": name,
        "isaac_task": cfg["isaac_task"],
        "budget": f"{eureka['eval_num_envs']} envs x {eureka['train_iterations']} iters",
        "human_success": (human.get("success_rate")
                          if human and human.get("status") == "success" else None),
        "runs": len(curves),
        "first_iteration_best": statistics.mean(firsts) if firsts else None,
        "final_best_mean": statistics.mean(finals) if finals else None,
        "final_best_std": statistics.stdev(finals) if len(finals) > 1 else 0.0 if finals else None,
        "final_best_per_run": finals,
        "best_reward": best[0] if best else None,
        "best_success": best[1] if best else None,
        "execute_rate": executed / total if total else None,
        "figure": str(figure) if figure else None,
    }


def write_summary(sweep_dir, rows):
    (sweep_dir / "summary.json").write_text(json.dumps(rows, indent=2))

    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    lines = [
        "# Eureka sweep",
        "",
        "Success rate of the best reward found (cumulative best at the last "
        "iteration), mean ± std across restarts, against Isaac Lab's "
        "hand-written reward trained at the same budget.",
        "",
        "| Task | Budget | Human | Eureka iter 1 | Eureka final | Runs | Exec rate | Figure |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        final = (f"{fmt(r['final_best_mean'])} ± {fmt(r['final_best_std'])}"
                 if r["final_best_mean"] is not None else "—")
        figure = (f"[png]({os.path.relpath(r['figure'], sweep_dir)})"
                  if r["figure"] else "—")
        lines.append(f"| {r['task']} | {r['budget']} | {fmt(r['human_success'])} | "
                     f"{fmt(r['first_iteration_best'])} | {final} | {r['runs']} | "
                     f"{fmt(r['execute_rate'])} | {figure} |")
    lines.append("")
    for r in rows:
        if r["best_reward"]:
            lines.append(f"- **{r['task']}** best reward ({fmt(r['best_success'])}): "
                         f"`{os.path.relpath(r['best_reward'], sweep_dir)}`")
    (sweep_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def read_json(path):
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=DEFAULT_TASKS,
                        help=f"Tasks to run, in order (default: {' '.join(DEFAULT_TASKS)}).")
    parser.add_argument("--sweep-dir", default=None,
                        help="Output directory relative to the skill root; reuse "
                             "one to resume (default: outputs/sweeps/<timestamp>).")
    parser.add_argument("--runs", type=int, default=None,
                        help="Restarts per task (default: config's num_runs; paper: 5).")
    parser.add_argument("--first-run", type=int, default=None,
                        help="Keep the restarts before this one and start here, counting "
                             "from 0. One task at a time, since tasks stop at different "
                             "restarts. Use with --sweep-dir.")
    parser.add_argument("--iterations", type=int, default=None,
                        help="Eureka iterations per restart (default: config; paper: 5).")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="K, candidates per iteration (default: config; paper: 16).")
    parser.add_argument("--eval-concurrency", type=int, default=None,
                        help="Candidates training at once on the GPU (default: "
                             "config's eval_max_concurrency). Measure the gain "
                             "first: tests/measure_eval_concurrency.py.")
    parser.add_argument("--seed", type=int, default=None,
                        help="PPO/env seed for every candidate and the human baseline.")
    parser.add_argument("--baseline-only", action="store_true",
                        help="Only train the human reward per task: one eval each, "
                             "to check every task learns at its configured budget "
                             "before spending hours on the search.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the plan, commands and time estimate; run nothing.")
    args = parser.parse_args()
    if args.first_run and len(args.tasks) != 1:
        parser.error("--first-run needs exactly one task in --tasks")
    if args.first_run and not args.sweep_dir:
        parser.error("--first-run needs --sweep-dir: a new folder has no restarts to keep")

    docker = load_config(SKILL_ROOT / "cfg/reach.yaml")["docker"]
    python = docker["python"]
    if not Path(python).exists() and not args.dry_run:
        relaunch_in_container()

    stamp = time.strftime("%Y-%m-%d_%H%M")
    sweep_dir = (SKILL_ROOT / (args.sweep_dir or f"outputs/sweeps/{stamp}")).resolve()
    overrides = {"--runs": args.runs, "--first-run": args.first_run,
                 "--iterations": args.iterations,
                 "--num-samples": args.num_samples, "--seed": args.seed,
                 "--eval-concurrency": args.eval_concurrency}

    # --- plan ---
    configs, total_seconds = {}, 0.0
    print(f"[sweep] {sweep_dir}")
    for name in args.tasks:
        cfg = load_config(SKILL_ROOT / TASKS[name])
        if args.seed is not None:
            cfg["eureka"]["seed"] = args.seed
        configs[name] = cfg
        e = cfg["eureka"]
        runs = args.runs or e.get("num_runs", 1)
        iterations = args.iterations or e["iterations"]
        k = args.num_samples or e.get("num_samples", 4)
        evals = 1 if args.baseline_only else 1 + (runs - (args.first_run or 0)) * iterations * k
        seconds = evals * e.get("eval_seconds_estimate", 90)
        total_seconds += seconds
        print(f"  {name:10s} {cfg['isaac_task']:30s} "
              f"{e['eval_num_envs']} envs x {e['train_iterations']} iters   "
              + ("baseline only" if args.baseline_only else
                 f"{runs} run(s) x {iterations} iter x K={k} + baseline")
              + f" = {evals} evals, ~{seconds / 3600:.1f}h")
    print(f"  total ~{total_seconds / 3600:.1f}h (from each config's "
          f"eval_seconds_estimate, one candidate at a time)")

    # --- run ---
    rows = []
    for name in args.tasks:
        cfg = configs[name]
        runs = args.runs or cfg["eureka"].get("num_runs", 1)
        iterations = args.iterations or cfg["eureka"]["iterations"]
        task_dir = sweep_dir / name
        if not args.dry_run:
            task_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'#' * 70}\n  {name}: {cfg['isaac_task']}\n{'#' * 70}")

        human = human_baseline(cfg, task_dir, python, args.dry_run)
        if args.dry_run:
            if not args.baseline_only:
                eureka_search(TASKS[name], task_dir, python, overrides, True, runs, iterations)
            continue
        if args.baseline_only:
            rows.append(task_summary(name, cfg, task_dir, [], human, None))
            continue

        eureka_search(TASKS[name], task_dir, python, overrides, False, runs, iterations)
        dirs = run_dirs(task_dir)
        figure = plot(cfg, task_dir, dirs, human, python) if dirs else None
        if not dirs:
            print(f"[sweep] {name}: no candidate metrics, nothing to plot")
        rows.append(task_summary(name, cfg, task_dir, dirs, human, figure))
        # Rewritten after every task, so a sweep stopped midway still leaves
        # a summary of what finished.
        write_summary(sweep_dir, rows)

    if args.baseline_only and rows:
        write_summary(sweep_dir, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
