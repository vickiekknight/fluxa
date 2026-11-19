"""One Isaac Sim process per measurement, for scripts that run several.

    if stream_running(): ...               # skews every number; pause it first
    result, error = run_worker(cmd, log_path, timeout, tag)    # orchestrator side
    finish(tag, result)                                        # worker side

A SimulationContext is built once per process, so a script that measures
several configurations (sdf_speed_test.py, asset_probe.py) runs itself again
as a worker for each one. The worker prints one tagged JSON line and
hard-exits; the orchestrator keeps Kit's log in a file and reads that line
back. Stdlib only: the orchestrator never imports Isaac Sim.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

STREAM_KIT = "isaacsim.exp.full.streaming.kit"
PAUSE_HINT = f"docker exec fluxa-isaacsim-container pkill -STOP -f {STREAM_KIT}"


def stream_running():
    """True if the streaming Isaac Sim is running and not paused (ps state T).
    It uses about a third of the GPU, so measurements taken beside it are off.
    Pause it, never kill it: it is the container's PID 1 child."""
    out = subprocess.run(["ps", "-eo", "stat=,args="], capture_output=True, text=True).stdout
    for line in out.splitlines():
        stat, _, cmd = line.strip().partition(" ")
        if STREAM_KIT in cmd and "pkill" not in cmd:
            return not stat.startswith("T")
    return False


def last_error(log_path):
    """The most telling line of a failed run's log: out of memory first, else
    the last exception line."""
    lines = Path(log_path).read_text(errors="replace").splitlines()
    for line in reversed(lines):
        if "out of memory" in line.lower() or "OOM" in line:
            return line.strip()[:200]
    for line in reversed(lines):
        if "Error" in line or "Exception" in line:
            return line.strip()[:200]
    return lines[-1].strip()[:200] if lines else "no output"


def run_worker(cmd, log_path, timeout, tag):
    """Run one worker; Kit's output goes to log_path. Returns (result, error):
    the worker's result dict if it reported status "ok", else None and the
    best error message available."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timed_out = False
    try:
        with open(log_path, "w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    result = None
    for line in log_path.read_text(errors="replace").splitlines():
        if line.startswith(tag):
            result = json.loads(line[len(tag):])
    if result is not None and result.get("status") == "ok":
        return result, None
    if result is not None and result.get("error"):
        return None, result["error"]
    return None, f"timed out after {timeout}s" if timed_out else last_error(log_path)


def finish(tag, result):
    """Worker side: report the result and hard-exit. simulation_app.close()
    hangs now and then (see reward-designer's eval_headless.py), and nothing
    is left worth cleaning up once the result is printed."""
    print(tag + json.dumps(result), flush=True)
    sys.stderr.flush()
    os._exit(0 if result.get("status") == "ok" else 1)
