"""Multi-task Eureka + sweep test. No GPU, no Isaac Sim, no API key, ~1 second.

Run from anywhere:
    python3 /home/vickie/fluxa/.agent/skills/reward-designer/tests/test_task_sweep.py

Reuses test_eureka_loop.py's throwaway sandbox under /tmp and its Gemini/W&B
stubs. Nothing in the real skill directory is touched.

Covers:
  1. task configs: `extends:` merges onto reach.yaml, every task names an
     isaac_task eval_headless.py knows, a robots entry, and a real prompt
  2. --out-dir: candidates, transcript, reward, policy and metrics all land
     under it, and container paths are derived from it (were hardcoded to
     outputs/candidates)
  3. restarts write to candidates/run<r>/ instead of overwriting each other
  4. --skip-final-train launches nothing after the search
  5. generated rewards import the task's mdp module, not reach's
  6. the reflection reports whichever task metric the eval recorded
  7. env context concatenates several source files, stripped
  8. sweep_tasks.py finds each restart's directory and summarises the run
  9. a watchdog timeout kills the whole process group
 10. candidates evaluated at once: overlap up to the limit, each result stays
     with its own candidate, selection is unaffected by finishing order, the
     timeout scales, and Ctrl-C kills what is live and starts nothing new
 11. --first-run keeps finished restarts, sets aside a partial one, still saves
     the best reward overall, and refuses restarts it cannot keep
 12. a Gemini request has a time limit; one that times out is retried, and one
     that always does costs that candidate only
 13. a search is marked done only if every restart reached its last iteration
"""
import ast
import importlib.util
import json
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
import test_eureka_loop as base  # noqa: E402

check = base.check
REAL_SKILL = base.REAL_SKILL


def task_metric_ids():
    """The keys of eval_headless.py's TASK_METRICS, read without importing Isaac."""
    tree = ast.parse((REAL_SKILL / "scripts/eval_headless.py").read_text())
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "TASK_METRICS" for t in node.targets)):
            return {k.value for k in node.value.keys}
    return set()


def import_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------- scenario 1
def scenario_task_configs():
    print("\n--- Scenario 1: task configs --------------------------------------")
    sys.path.insert(0, str(REAL_SKILL / "scripts"))
    from task_config import deep_merge, load_config

    merged = deep_merge({"a": {"x": 1, "y": [1, 2]}, "b": 1},
                        {"a": {"y": [3]}, "c": 2})
    check("nested mappings merge, lists replace",
          merged == {"a": {"x": 1, "y": [3]}, "b": 1, "c": 2}, str(merged))

    sweep = import_from(REAL_SKILL / "scripts/sweep_tasks.py", "sweep_real")
    known = task_metric_ids()
    reach = load_config(REAL_SKILL / "cfg/reach.yaml")
    for name, rel in sweep.TASKS.items():
        cfg = load_config(REAL_SKILL / rel)
        check(f"{name}: isaac_task has a TASK_METRICS entry",
              cfg.get("isaac_task") in known, f"{cfg.get('isaac_task')} not in {sorted(known)}")
        check(f"{name}: robots has its task_name", cfg["task_name"] in cfg["robots"])
        check(f"{name}: reward signature exists",
              (REAL_SKILL / cfg["reward_signature_file"]).is_file())
        check(f"{name}: inherits the search settings from reach.yaml",
              all(cfg["eureka"][k] == reach["eureka"][k]
                  for k in ("num_samples", "iterations", "model", "seed", "temperature")))
        if rel != "cfg/reach.yaml":
            check(f"{name}: writes outside outputs/ so it cannot clobber reach",
                  str(cfg.get("output_dir", "")).startswith("./outputs/tasks/"))
        signature = (REAL_SKILL / cfg["reward_signature_file"]).read_text()
        check(f"{name}: the prompt's mdp import matches reward_mdp_module",
              f"import {cfg['reward_mdp_module']} as mdp" in signature)


def make_manager(designer, mod, config, output_dir=None):
    manager = mod.EurekaManager(config, output_dir=output_dir)
    manager.robot_asset_name = "robot"
    manager.scene_entities = {"robot"} | set(manager.cfg["env_context"]["scene_entities"])
    return manager


# --------------------------------------------------------------- scenario 2-5
def scenario_out_dir_and_restarts():
    print("\n--- Scenario 2-5: out-dir, restarts, final train, mdp module ------")
    designer = base.build_sandbox("task_sweep")
    mod = base.load_module(designer)
    out = "outputs/sweeps/t/lift"
    manager = make_manager(designer, mod, "cfg/tasks/lift.yaml", output_dir=out)

    check("candidates live under --out-dir",
          manager.candidates_dir.resolve() == (designer / out / "candidates").resolve(),
          str(manager.candidates_dir))
    check("reward, policy and final metrics are redirected",
          all(manager.cfg[k].startswith(out) for k in
              ("reward_output_file", "policy_output_file", "final_metrics_file")))

    manager.shared_dir = "/isaac-sim/skill"
    check("container paths follow the candidates dir",
          manager._container_path(manager.candidates_dir / "iter0_k0_reward.py")
          == f"/isaac-sim/skill/{out}/candidates/iter0_k0_reward.py",
          manager._container_path(manager.candidates_dir / "iter0_k0_reward.py"))
    check("eval is told which task to build",
          manager._task_args() == ["--task", "Isaac-Lift-Cube-Franka-v0"], str(manager._task_args()))
    manager.cfg["eureka"]["success_threshold"] = 0.03
    check("a configured success threshold is passed through",
          manager._task_args()[-2:] == ["--success-threshold", "0.03"])

    # --- 5: the generated file imports the lift helpers ---
    raw = ("```python\n"
           "def lifted(env, object_cfg, height):\n"
           "    return (env.scene[object_cfg.name].data.root_pos_w[:, 2] > height).float()\n\n"
           'reward_dict = {"lifted": RewTerm(func=lifted, weight=1.0, '
           'params={"object_cfg": SceneEntityCfg("object"), "height": 0.04})}\n'
           "```")
    path, error = manager.inject_code(raw, candidate_id="iter0_k0")
    text = path.read_text() if path else ""
    check("a lift reward injects cleanly", path is not None, str(error))
    check("it imports the lift mdp module",
          "import isaaclab_tasks.manager_based.manipulation.lift.mdp as mdp" in text)
    check("and not reach's", "manipulation.reach.mdp" not in text)

    # --- 3 + 4: restarts and --skip-final-train ---
    manager.cfg["eureka"]["num_runs"] = 3
    manager.final_train = False
    seen_dirs = []

    def fake_search(self, task, run_index=0):
        seen_dirs.append(self.candidates_dir)
        reward = self.candidates_dir / "iter0_k0_reward.py"
        reward.write_text(f"# run {run_index}\n")
        (self.candidates_dir / "iter0_k0_metrics.json").write_text("{}")
        score = [0.2, 0.7, 0.4][run_index]
        return {"success_rate": score, "mean_reward": score, "status": "success"}, reward, None

    mod.EurekaManager.run_search = fake_search

    def no_popen(*a, **k):
        raise AssertionError("final training launched despite --skip-final-train")
    mod.subprocess = types.SimpleNamespace(Popen=no_popen)

    launched = None
    try:
        manager.main_loop("franka-lift")
    except AssertionError as exc:
        launched = str(exc)
    check("--skip-final-train launches nothing after the search", launched is None, launched or "")

    base_dir = designer / out / "candidates"
    check("each restart gets its own candidates/run<r>/",
          [d.resolve() for d in seen_dirs] == [(base_dir / f"run{r}").resolve() for r in range(3)],
          str(seen_dirs))
    check("no restart overwrote another's files",
          all((base_dir / f"run{r}/iter0_k0_reward.py").read_text() == f"# run {r}\n"
              for r in range(3)))
    final = designer / out / "reward_fn.py"
    check("the best restart's reward is saved under --out-dir",
          final.is_file() and final.read_text() == "# run 1\n")


# --------------------------------------------------------------- scenario 6-7
def scenario_reflection_and_context():
    print("\n--- Scenario 6-7: task metric reflection, env context -------------")
    designer = base.build_sandbox("task_sweep_reflection")
    mod = base.load_module(designer)
    manager = make_manager(designer, mod, "cfg/tasks/drawer.yaml")

    text = manager.build_reward_reflection({
        "reward_components": {"gripper_to_handle": [0.1, 0.5, 0.9]},
        "task_metric_name": "drawer_opening",
        "drawer_opening": [0.0, 0.12, 0.31],
        "success_rate": 0.4,
    })
    check("the drawer metric reaches the LLM under its own name",
          "drawer_opening: [" in text and "position_error" not in text, text)

    legacy = manager.build_reward_reflection({
        "reward_components": {}, "position_error": [0.3, 0.1], "success_rate": 0.9})
    check("a metrics file without task_metric_name still reads as position_error",
          "position_error: [" in legacy, legacy)

    first = designer / "env_a.py"
    second = designer / "env_b.py"
    first.write_text("class SceneCfg:\n    pass\n\nclass RewardsCfg:\n    secret = 1\n")
    second.write_text("class FrankaCfg:\n    arm = 'panda'\n")
    manager.cfg["env_context"] = {"source_file": [str(first), str(second)],
                                  "strip_classes": ["RewardsCfg"]}
    context = manager.load_env_context()
    check("both env source files are included",
          "class SceneCfg" in context and "class FrankaCfg" in context, context)
    check("each file is labelled", "# ---- env_a.py ----" in context)
    check("strip_classes applies to every file", "RewardsCfg" not in context, context)


# --------------------------------------------------------------- scenario 8
def scenario_sweep_summary():
    print("\n--- Scenario 8: sweep summary --------------------------------------")
    designer = base.build_sandbox("task_sweep_summary")
    sys.path.insert(0, str(designer / "scripts"))
    sweep = import_from(designer / "scripts/sweep_tasks.py", "sweep_sandbox")
    from task_config import load_config

    task_dir = designer / "outputs/sweeps/t/lift"
    # Two restarts; run1 improves at iteration 1, run0 never does. run2 has no
    # metrics (a restart that died before evaluating anything) and is ignored.
    scores = {0: {0: [0.1, 0.3], 1: [0.2, 0.25]},
              1: {0: [0.2, 0.0], 1: [0.6, 0.5]}}
    for run, iterations in scores.items():
        directory = task_dir / f"candidates/run{run}"
        directory.mkdir(parents=True)
        for i, ks in iterations.items():
            for k, score in enumerate(ks):
                (directory / f"iter{i}_k{k}_metrics.json").write_text(json.dumps(
                    {"status": "success", "success_rate": score}))
        (directory / "iter1_k2_metrics.json").write_text(json.dumps(
            {"status": "exception", "success_rate": 0.0}))
    (task_dir / "candidates/run2").mkdir()

    dirs = sweep.run_dirs(task_dir)
    check("one directory per restart that evaluated something",
          [d.name for d in dirs] == ["run0", "run1"], str(dirs))

    cfg = load_config(designer / "cfg/tasks/lift.yaml")
    row = sweep.task_summary("lift", cfg, task_dir, dirs,
                             {"status": "success", "success_rate": 0.45}, None)
    check("final cumulative best per run", row["final_best_per_run"] == [0.3, 0.6],
          str(row["final_best_per_run"]))
    check("mean across runs", abs(row["final_best_mean"] - 0.45) < 1e-9)
    check("first-iteration best is averaged too", abs(row["first_iteration_best"] - 0.25) < 1e-9)
    check("the best reward is the global best", row["best_success"] == 0.6
          and row["best_reward"].endswith("run1/iter1_k0_reward.py"), str(row["best_reward"]))
    check("failed candidates count against the execute rate",
          abs(row["execute_rate"] - 8 / 10) < 1e-9, str(row["execute_rate"]))

    sweep.write_summary(task_dir.parent, [row])
    summary = (task_dir.parent / "summary.md").read_text()
    check("summary.md has the task's row", "| lift |" in summary and "0.450" in summary, summary)
    check("summary.json round-trips",
          json.loads((task_dir.parent / "summary.json").read_text())[0]["task"] == "lift")


def scenario_watchdog_kills_group():
    """A watchdog timeout must take down cmd's children, not just cmd.

    proc.kill() reached only /isaac-sim/python.sh; the python under it, and
    its evals, kept training. Here the "grandchild" is a backgrounded sleep. Its
    output goes to /dev/null so that, if the fix regresses, run_logged still
    returns and this fails instead of hanging on the open pipe.
    """
    print("\n--- Scenario 9: watchdog kills the process group -----------------")
    import os
    import time
    sweep = import_from(REAL_SKILL / "scripts/sweep_tasks.py", "sweep_watchdog")
    work = base.SANDBOX_ROOT / "watchdog"
    work.mkdir(parents=True, exist_ok=True)
    pid_file = work / "grandchild.pid"
    pid_file.unlink(missing_ok=True)

    cmd = ["bash", "-c",
           f"sleep 300 >/dev/null 2>&1 & echo $! > {pid_file}; wait"]
    start = time.time()
    returncode = sweep.run_logged(cmd, work / "run.log", timeout=1)
    check("the watchdog ends the run", time.time() - start < 30,
          f"took {time.time() - start:.0f}s")
    check("the run reports it was killed", returncode == -9, str(returncode))

    def alive(pid):
        # Read, not exists-then-read: the process can vanish between the two,
        # and /proc then raises ProcessLookupError rather than FileNotFoundError.
        try:
            return Path(f"/proc/{pid}/stat").read_text().split(") ")[-1][0] != "Z"
        except (FileNotFoundError, ProcessLookupError):
            return False

    pid = int(pid_file.read_text())
    for _ in range(20):  # reparented to init, which reaps it shortly
        if not alive(pid):
            break
        time.sleep(0.1)
    check("the grandchild is killed too", not alive(pid), f"pid {pid} still running")
    if alive(pid):
        os.kill(pid, 9)


def scenario_concurrent_evals():
    print("\n--- Scenario 10: candidates evaluated at once ---------------------")
    designer = base.build_sandbox("eval_concurrency")
    mod = base.load_module(designer)
    manager = mod.EurekaManager("cfg/reach.yaml")

    # --- default: sequential, on the calling thread, in order ---
    threads, order = set(), []

    def recording_eval(self, task_name, candidate_id=""):
        threads.add(threading.get_ident())
        order.append(candidate_id)
        return {"status": "success", "success_rate": 0.1, "id": candidate_id}

    mod.EurekaManager.run_evaluation = recording_eval
    pending = [{"candidate_id": f"c{k}", "metrics": None} for k in range(3)]
    manager._evaluate_candidates("franka-reach", pending)
    check("by default evals run one at a time, in order",
          order == ["c0", "c1", "c2"], str(order))
    check("the default path uses no worker threads",
          threads == {threading.get_ident()}, str(threads))

    # --- overlap, bounded, and each result on its own candidate ---
    manager.cfg["eureka"]["eval_max_concurrency"] = 3
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}
    # The first three only return once all three are in flight, so a sequential
    # loop fails here instead of passing by luck.
    three_in = threading.Barrier(3, timeout=5)

    def overlapping_eval(self, task_name, candidate_id=""):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        if int(candidate_id[1:]) < 3:
            three_in.wait()
        # Later candidates return sooner, so they finish out of order.
        time.sleep(0.01 * (6 - int(candidate_id[1:])))
        with lock:
            state["active"] -= 1
        return {"status": "success", "success_rate": 0.1, "id": candidate_id}

    mod.EurekaManager.run_evaluation = overlapping_eval
    pending = [{"candidate_id": f"c{k}", "metrics": None} for k in range(6)]
    manager._evaluate_candidates("franka-reach", pending)
    check("evals overlap up to eval_max_concurrency", state["peak"] == 3,
          f"peak={state['peak']}")
    check("each result lands on its own candidate",
          all(r["metrics"]["id"] == r["candidate_id"] for r in pending),
          str([r["metrics"] for r in pending]))

    # --- the timeout scales for candidates, not for the solo final training ---
    single = manager._eval_timeout(300)
    check("the timeout scales with what shares the GPU",
          manager._eval_timeout(300, sharing_gpu_with=3) == single * 3)
    check("a solo eval keeps the unscaled timeout", single == 900, str(single))

    # --- a whole search: selection ignores finishing order ---
    designer = base.build_sandbox("eval_concurrency_search")
    mod = base.load_module(designer)
    scores = {"iter0_k0": 0.7, "iter0_k1": 0.3, "iter1_k0": 0.1, "iter1_k1": 0.2}

    def scored_eval(self, task_name, candidate_id=""):
        # k0 finishes after k1, so "last finished" and "best" disagree.
        time.sleep(0.05 if candidate_id.endswith("k0") else 0)
        return {"mean_reward": 1.0, "success_rate": scores[candidate_id],
                "reward_components": {"t": [0.1]}, "position_error": [0.1],
                "status": "success"}

    manager, _ = base.make_manager(mod, designer, scored_eval)
    manager.cfg["eureka"]["eval_max_concurrency"] = 2
    manager.main_loop("franka-reach")
    reward = (designer / "outputs/reward_fn.py").read_text()
    check("the best candidate wins whatever finished last", "r_iter0_k0" in reward)

    # --- Ctrl-C: kill what is live, start nothing more ---
    designer = base.build_sandbox("eval_concurrency_interrupt")
    mod = base.load_module(designer)
    manager = mod.EurekaManager("cfg/reach.yaml")
    manager.in_container = True
    manager.cfg["eureka"]["eval_max_concurrency"] = 2
    launched, pkilled = [], []
    both_running = threading.Event()

    class FakeProc:
        def __init__(self):
            self.killed = threading.Event()

        def wait(self, timeout=None):
            self.killed.wait(5)
            return -9

        def kill(self):
            self.killed.set()

    def popen(*a, **k):
        launched.append(FakeProc())
        if len(launched) == 2:
            both_running.set()
        return launched[-1]

    mod.subprocess = types.SimpleNamespace(
        Popen=popen, run=lambda cmd, **k: pkilled.append(cmd),
        TimeoutExpired=subprocess.TimeoutExpired, STDOUT=subprocess.STDOUT)

    pending = [{"candidate_id": f"iter0_k{k}", "metrics": None} for k in range(5)]

    def press_ctrl_c():
        # A real Ctrl-C goes to the main thread, wherever the workers are. Raising
        # KeyboardInterrupt in a worker instead only surfaces once pool.map has
        # waited out the candidates ahead of it, and those depend on launch order.
        both_running.wait(5)
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    threading.Thread(target=press_ctrl_c, daemon=True).start()
    interrupted = False
    start = time.time()
    try:
        manager._evaluate_candidates("franka-reach", pending)
    except KeyboardInterrupt:
        interrupted = True
    check("the interrupt propagates", interrupted)
    check("it does not wait for a running eval to finish", time.time() - start < 4,
          f"took {time.time() - start:.1f}s")
    check("queued candidates are not started", len(launched) == 2, f"{len(launched)} launched")
    check("every eval still running was killed", all(p.killed.is_set() for p in launched))
    check("its Isaac Sim child is killed by --output path too",
          len(pkilled) == len(launched) and all("pkill" in c for c in pkilled),
          str(pkilled))
    check("no eval is left registered as live", not manager._live_evals)


# --------------------------------------------------------------- scenario 11
def scenario_first_run():
    print("\n--- Scenario 11: --first-run keeps finished restarts ---------------")
    designer = base.build_sandbox("first_run")
    mod = base.load_module(designer)
    out = "outputs/sweeps/t/lift"
    candidates = designer / out / "candidates"

    def write_candidate(run, candidate_id, score):
        directory = candidates / run
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{candidate_id}_reward.py").write_text(f"# {run} {candidate_id}\n")
        (directory / f"{candidate_id}_metrics.json").write_text(
            json.dumps({"success_rate": score, "status": "success"}))

    write_candidate("run0", "iter0_k0", 0.9)
    write_candidate("run0", "iter1_k0", 0.3)
    write_candidate("run1", "iter0_k7", 0.1)  # left by a restart that was stopped
    kept = sorted(p.read_text() for p in (candidates / "run0").iterdir())

    searched = []

    def fake_search(self, task, run_index=0):
        searched.append(run_index)
        reward = self.candidates_dir / "iter0_k0_reward.py"
        reward.write_text(f"# new {run_index}\n")
        (self.candidates_dir / "iter0_k0_metrics.json").write_text("{}")
        return {"success_rate": 0.5, "mean_reward": 0.5, "status": "success"}, reward, None

    mod.EurekaManager.run_search = fake_search

    def run(first_run, num_runs=3, output_dir=out):
        manager = make_manager(designer, mod, "cfg/tasks/lift.yaml", output_dir=output_dir)
        manager.cfg["eureka"].update(num_runs=num_runs, iterations=2)
        manager.final_train = False
        manager.first_run = first_run
        manager.main_loop("franka-lift")

    run(first_run=1)
    check("only the restarts from --first-run on are searched", searched == [1, 2], str(searched))
    check("the kept restart's files are untouched",
          sorted(p.read_text() for p in (candidates / "run0").iterdir()) == kept)
    check("the partial restart's leftovers are out of the new run1",
          not (candidates / "run1/iter0_k7_metrics.json").exists())
    moved = list(candidates.glob("replaced_run1_*/iter0_k7_metrics.json"))
    check("and kept, under a name the figure does not pick up",
          len(moved) == 1 and not moved[0].parent.name.startswith("run"), str(moved))
    final = designer / out / "reward_fn.py"
    check("the saved reward is the best overall, from the kept restart",
          final.is_file() and final.read_text() == "# run0 iter0_k0\n")

    searched.clear()
    write_candidate("run1", "iter0_k0", 0.2)  # run1 now stops short of iteration 2
    for label, kwargs in (("a restart that did not finish",
                           {"first_run": 2}),
                          ("restarts that do not exist",
                           {"first_run": 1, "output_dir": "outputs/sweeps/t/empty"}),
                          ("a --first-run past the last restart",
                           {"first_run": 3})):
        refused = False
        try:
            run(**kwargs)
        except SystemExit:
            refused = True
        check(f"refuses to keep {label}", refused and not searched, str(searched))

    # The real parser, which stops before it needs the container.
    sweep = [sys.executable, str(REAL_SKILL / "scripts/sweep_tasks.py")]
    several = subprocess.run(sweep + ["--tasks", "lift", "drawer", "--first-run", "1",
                                      "--sweep-dir", "outputs/sweeps/t", "--dry-run"],
                             capture_output=True, text=True)
    check("the sweep refuses it for several tasks, which stop at different restarts",
          several.returncode == 2, several.stderr[-200:])
    no_dir = subprocess.run(sweep + ["--tasks", "lift", "--first-run", "1", "--dry-run"],
                            capture_output=True, text=True)
    check("and without --sweep-dir, where nothing could be kept",
          no_dir.returncode == 2, no_dir.stderr[-200:])
    passed = subprocess.run(sweep + ["--tasks", "lift", "--runs", "2", "--first-run", "1",
                                     "--sweep-dir", "outputs/sweeps/t", "--dry-run"],
                            capture_output=True, text=True)
    check("the sweep passes it on to the search", "--first-run 1" in passed.stdout,
          passed.stdout[-300:] + passed.stderr[-200:])


# --------------------------------------------------------------- scenario 12
def scenario_gemini_timeout():
    print("\n--- Scenario 12: Gemini request time limit -------------------------")
    designer = base.build_sandbox("llm_timeout")
    mod = base.load_module(designer)

    client_args = {}
    real_client = mod.genai.Client

    def recording_client(**kwargs):
        client_args.update(kwargs)
        return real_client(**kwargs)

    mod.genai.Client = recording_client
    try:
        manager = make_manager(designer, mod, "cfg/tasks/lift.yaml")
    finally:
        mod.genai.Client = real_client
    check("the client is given the 5 minute limit, in milliseconds",
          client_args.get("http_options", {}).get("timeout") == 300_000, str(client_args))

    class FakeTimeout(Exception):
        """Like httpx.ReadTimeout, which the real client raises: it has no .code."""

    calls = []

    def time_out_first(n):
        def generate_content(**kwargs):
            calls.append(kwargs)
            if len(calls) <= n:
                raise FakeTimeout("timed out")
            return types.SimpleNamespace(text="a reward")
        return generate_content

    manager.cfg["eureka"].update(llm_max_attempts=4, llm_backoff_seconds=0)
    manager.system_prompt = "system"  # normally built when the search starts

    manager.client = types.SimpleNamespace(
        models=types.SimpleNamespace(generate_content=time_out_first(2)))
    text, error = manager._generate_candidate("prompt")
    check("a request that times out is retried until it succeeds",
          text == "a reward" and error is None and len(calls) == 3, f"{text!r} {error!r} {len(calls)}")

    calls.clear()
    manager.client = types.SimpleNamespace(
        models=types.SimpleNamespace(generate_content=time_out_first(99)))
    text, error = manager._generate_candidate("prompt")
    check("one that always times out stops at the attempt limit, as a candidate error",
          text is None and error and len(calls) == 4, f"{text!r} {error!r} {len(calls)}")


# --------------------------------------------------------------- scenario 13
def scenario_search_done_marker():
    print("\n--- Scenario 13: search_done only for a finished search ------------")
    designer = base.build_sandbox("search_done")
    sys.path.insert(0, str(designer / "scripts"))
    sweep = import_from(designer / "scripts/sweep_tasks.py", "sweep_search_done")

    def search(name, finished, runs=2, iterations=5):
        """Run eureka_search over a search that exits 0, leaving `finished` behind."""
        task_dir = designer / "outputs/sweeps/t" / name
        task_dir.mkdir(parents=True)
        calls = []

        def fake_run_logged(cmd, log):
            calls.append(cmd)
            for directory, iteration in finished:
                path = task_dir / "candidates" / directory
                path.mkdir(parents=True, exist_ok=True)
                (path / f"iter{iteration}_k0_metrics.json").write_text("{}")
            return 0

        sweep.run_logged = fake_run_logged
        result = sweep.eureka_search("cfg/tasks/lift.yaml", task_dir, "python", {}, False,
                                     runs, iterations)
        return result, (task_dir / "search_done").exists(), task_dir, calls

    _, marked, _, _ = search("no_credits", [])
    check("a search that trained nothing is not marked done (drawer's 402s)", not marked)
    _, marked, _, _ = search("cut_short", [("run0", 4), ("run1", 0)])
    check("nor one with a restart cut short (lift's run1)", not marked)
    _, marked, _, _ = search("one_missing", [("run0", 4)])
    check("nor one missing a restart", not marked)

    result, marked, task_dir, calls = search("finished", [("run0", 4), ("run1", 4)])
    check("a finished search is marked done", result and marked)
    check("and is skipped when resuming",
          sweep.eureka_search("cfg/tasks/lift.yaml", task_dir, "python", {}, False, 2, 5)
          and len(calls) == 1, str(calls))
    _, marked, _, _ = search("single", [("", 4)], runs=1)
    check("a single restart is found directly under candidates/", marked)


def main():
    base.stub_external_modules()
    import os
    os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")

    print("=" * 70)
    for name, fn in [("task configs", scenario_task_configs),
                     ("out-dir/restarts", scenario_out_dir_and_restarts),
                     ("reflection/context", scenario_reflection_and_context),
                     ("sweep summary", scenario_sweep_summary),
                     ("watchdog", scenario_watchdog_kills_group),
                     ("first run", scenario_first_run),
                     ("gemini timeout", scenario_gemini_timeout),
                     ("search_done marker", scenario_search_done_marker),
                     ("concurrent evals", scenario_concurrent_evals)]:
        try:
            fn()
        except Exception as exc:  # a crash is a failure, not an abort
            import traceback
            traceback.print_exc()
            check(f"{name} ran without crashing", False, repr(exc))

    print("\n" + "=" * 70)
    if base.FAILURES:
        print(f"FAILED: {len(base.FAILURES)} check(s)")
        for label in base.FAILURES:
            print(f"  - {label}")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
