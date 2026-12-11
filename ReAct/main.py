import json
import os
import time
import traceback
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from environment import WebShopEnv
from llm import LLM
from act import Act
from react import ReAct

NUM_TASKS = 100

RESULT_DIR = Path("results")
RESULT_FILE = RESULT_DIR / "results.json"
LOG_DIR = RESULT_DIR / "logs"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

def load_results():
    if RESULT_FILE.exists():
        with open(RESULT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_results(results):
    temp_file = RESULT_FILE.with_suffix(".tmp")
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_file, RESULT_FILE)

def run_experiment(agent, name, results, thinking=False):
    results.setdefault(name, {})
    method_log_dir = LOG_DIR / name
    method_log_dir.mkdir(parents=True, exist_ok=True)
    for i in range(NUM_TASKS):
        session_id = f"fixed_{i}"
        if session_id in results[name]:
            reward = results[name][session_id]["reward"]
            print(f"[SKIP] {name} {i}, Reward: {reward}")
            continue
        print(f"[RUN] {name} {i}", flush=True)
        start_time = time.perf_counter()
        log_file = method_log_dir / f"{session_id}.log"
        with open(log_file, "a", encoding="utf-8") as f:
            with redirect_stdout(f), redirect_stderr(f):
                print("\n========== New Attempt ==========")
                print("Method:", name)
                print("Task:", session_id)
                try:
                    reward = agent.run(session_id, thinking=thinking)
                except Exception:
                    traceback.print_exc(file=f)
                    raise
        elapsed = time.perf_counter() - start_time
        results[name][session_id] = {
            "reward": reward,
            "success": reward == 1.0,
            "done": agent.env.done,
            "elapsed_seconds": elapsed,
        }
        save_results(results)
        print(
            f"[DONE] {name} {i}, "
            f"Reward: {reward:.4f}, "
            f"Time: {elapsed:.2f}s"
        )
    records = [
        results[name][f"fixed_{i}"]
        for i in range(NUM_TASKS)
    ]
    tot = sum(r["reward"] for r in records)
    suc = sum(r["reward"] == 1.0 for r in records)
    partial = sum(r["reward"] > 0 for r in records)
    print("\n" + "=" * 60)
    print(name)
    print("Total Reward:", tot)
    print("Average Reward:", tot / NUM_TASKS)
    print("Success Rate:", suc / NUM_TASKS)
    print("Nonzero Reward Rate:", partial / NUM_TASKS)
    print("=" * 60)


if __name__ == '__main__':
    env = WebShopEnv()
    llm = LLM()
    results = load_results()
    agent1 = Act(llm, env)
    agent2 = ReAct(llm, env)
    run_experiment(agent1, "Act_Without_Thinking", results, thinking=False)
    run_experiment(agent2, "ReAct_Without_Thinking", results, thinking=False)
    run_experiment(agent1, "Act_With_Thinking", results, thinking=True)
    run_experiment(agent2, "ReAct_With_Thinking", results, thinking=True)
    print("All experiments completed.")
