import os
import json
import math
import re
import csv
import time
import argparse
import hashlib
import multiprocessing as mp
from datetime import datetime
from fractions import Fraction
from collections import Counter
import dotenv
import httpx2
from openai import OpenAI

dotenv.load_dotenv()
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL = os.getenv("MODEL")

MAX_DEPTH = 3
K = 5
LAMBDA = 0.5
N_ACTIONS = 5
VALUE_RETRIES = 3
DATA_PATH = os.path.join("data", "Game of 24", "24_extract.csv")
RESULT_DIR = os.path.join("lats_rev", "result")
CHECKPOINT_VERSION = 1

cot_prompt = """
Use numbers and basic arithmetic operations (+ - * /) to obtain 24. Each step, you are only allowed to choose two of the remaining numbers to obtain a new number.

Input: 4 4 6 8
Steps:
4 + 8 = 12 (left: 4 6 12)
6 - 4 = 2 (left: 2 12)
2 * 12 = 24 (left: 24)
Answer: (6 - 4) * (4 + 8) = 24

Input: 2 9 10 12
Steps:
12 * 2 = 24 (left: 9 10 24)
10 - 9 = 1 (left: 1 24)
24 * 1 = 24 (left: 24)
Answer: (12 * 2) * (10 - 9) = 24

Input: 4 9 10 13
Steps:
13 - 10 = 3 (left: 3 4 9)
9 - 3 = 6 (left: 4 6)
4 * 6 = 24 (left: 24)
Answer: 4 * (9 - (13 - 10)) = 24

Input: 1 4 8 8
Steps:
8 / 4 = 2 (left: 1 2 8)
1 + 2 = 3 (left: 3 8)
3 * 8 = 24 (left: 24)
Answer: (1 + 8 / 4) * 8 = 24

Input: 5 5 5 9
Steps:
5 + 5 = 10 (left: 5 9 10)
10 + 5 = 15 (left: 9 15)
15 + 9 = 24 (left: 24)
Answer: ((5 + 5) + 5) + 9 = 24

Input: {input}
"""

value_prompt = """You are evaluating a reasoning trajectory for the Game of 24.

Given the original numbers, the actions taken so far, and the remaining numbers, evaluate the trajectory.

Consider:
1. Whether all previous arithmetic operations are correct.
2. Whether the remaining numbers are consistent with the operations.
3. Whether the current state has a realistic possibility of reaching 24.
4. How promising the current trajectory is for solving the task.

Assign an integer score from 1 to 10:
- 1: The trajectory is incorrect or extremely unlikely to reach 24.
- 3: The trajectory is valid but has very poor prospects.
- 5: The trajectory is valid with uncertain prospects.
- 7: The trajectory is promising.
- 10: The trajectory is highly promising or has already reached 24.

You MUST follow this output format:
SCORE: <integer>

Replace <integer> with a number from 1 to 10.

IMPORTANT:
- Output exactly ONE line.
- Do not provide explanations.
- Do not output any additional text.
- Do not use Markdown or code blocks.

Original input: {question}

Trajectory:
{trajectory}

Current remaining numbers: {state}
"""

client = None

def call(sprompt, uprompt, stats, kind):
    global client
    if client is None:
        client = OpenAI(
            api_key=API_KEY,
            base_url=BASE_URL,
            http_client=httpx2.Client(trust_env=False),
            timeout=120.0,
            max_retries=3
        )
    start = time.perf_counter()
    stats["llm_calls"] += 1
    stats[kind + "_calls"] += 1
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": sprompt},
                {"role": "user", "content": uprompt}
            ],
            max_tokens=4096,
            temperature=0.5
        )
        if response.usage is not None:
            stats["prompt_tokens"] += response.usage.prompt_tokens or 0
            stats["completion_tokens"] += response.usage.completion_tokens or 0
            stats["usage_reported_calls"] += 1
        return response.choices[0].message.content or ""
    finally:
        elapsed = time.perf_counter() - start
        stats["llm_time"] += elapsed
        stats[kind + "_time"] += elapsed

def new_memory():
    return {
        "actions": {},
        "values": {},
        "solutions": {},
        "failures": Counter()
    }

def state_key(node):
    return tuple(sorted(node.numbers))

NUMBER = r"-?(?:\d+/\d+|\d+(?:\.\d+)?)"
ACTION_PATTERN = re.compile(
    rf"\s*({NUMBER})\s*([+\-*/])\s*({NUMBER})\s*=\s*({NUMBER})\s*"
)

def action_key(action):
    match = ACTION_PATTERN.fullmatch(action)
    if match is None:
        return action.strip()
    a, op, b, claimed = match.groups()
    try:
        return f"{Fraction(a)} {op} {Fraction(b)} = {Fraction(claimed)}"
    except (ValueError, ZeroDivisionError):
        return action.strip()

def generate_actions(node, n, stats):
    prompt = cot_prompt.format(input=node.question)
    prompt += "\nSteps:\n"
    for action, observation in zip(node.actions, node.observations):
        prompt += f"{action} (left: {observation})\n"
    actions = []
    for _ in range(n):
        response = call("", prompt, stats, "action")
        for line in response.splitlines():
            line = line.strip().replace("×", "*").replace("÷", "/").replace("−", "-")
            if "=" not in line or line.lower().startswith("answer:"):
                continue
            line = re.sub(
                r"^(?:step\s*\d+\s*:\s*|\d+[.)]\s+)",
                "",
                line,
                flags=re.I
            )
            action = line.split("(left:", 1)[0].strip()
            if action and step(node, action) is not None:
                actions.append(action)
                break
        else:
            stats["invalid_action_responses"] += 1
    return actions

def evaluate(node, memory, stats):
    traj = []
    for i, (action, observation) in enumerate(zip(node.actions, node.observations)):
        traj.append(f"Action {i}: {action}\nObservation {i}: {observation}")
    traj = "\n\n".join(traj)
    if not traj:
        traj = "No action has been taken yet."
    uprompt = value_prompt.format(
        question=node.question,
        trajectory=traj,
        state=" ".join(str(x) for x in node.numbers)
    )
    key = uprompt
    if memory is not None and key in memory["values"]:
        stats["value_cache_hits"] += 1
        node.lm_score = memory["values"][key]
        return node.lm_score
    for _ in range(VALUE_RETRIES):
        response = call("", uprompt, stats, "value")
        match = re.fullmatch(r"SCORE:[ \t]*(10|[1-9])", response.strip(), flags=re.I)
        if match:
            score = int(match.group(1))
            node.lm_score = (score - 1) / 9.0
            if memory is not None:
                memory["values"][key] = node.lm_score
            return node.lm_score
        stats["invalid_value_responses"] += 1
    stats["value_fallbacks"] += 1
    node.lm_score = 0.5
    print("评估格式错误，使用临时中性评分:", repr(response[:200]))
    return node.lm_score

class Node:
    def __init__(self, question, parent=None, action=None, observation=None, numbers=None):
        self.question = question
        self.parent = parent
        self.children = []
        self.depth = 0 if parent is None else parent.depth + 1
        self.actions = [] if parent is None else parent.actions.copy()
        self.observations = [] if parent is None else parent.observations.copy()
        if action is not None:
            self.actions.append(action)
        if observation is not None:
            self.observations.append(observation)
        if numbers is not None:
            self.numbers = numbers.copy()
        elif parent is not None:
            self.numbers = parent.numbers.copy()
        else:
            self.numbers = [Fraction(x) for x in question.split()]
        self.visits = 1
        self.value = 0.0
        self.reward = 0.0
        self.lm_score = 0.0
        self.sc_score = 0.0
        self.expansions = 0

    def uct(self, w=1.0):
        if self.parent is None:
            return self.value
        return self.value + w * math.sqrt(
            math.log(self.parent.visits) / self.visits
        )

    def update(self, reward):
        self.visits += 1
        self.value = (
            self.value * (self.visits - 1) + reward
        ) / self.visits

def step(node, action):
    match = ACTION_PATTERN.fullmatch(action)
    if not match:
        return None
    a, op, b, claimed = match.groups()
    try:
        a, b, claimed = Fraction(a), Fraction(b), Fraction(claimed)
    except (ValueError, ZeroDivisionError):
        return None
    if a not in node.numbers or b not in node.numbers:
        return None
    if a == b and node.numbers.count(a) < 2:
        return None
    if op == "+":
        value = a + b
    elif op == "-":
        value = a - b
    elif op == "*":
        value = a * b
    else:
        if b == 0:
            return None
        value = a / b
    if value != claimed:
        return None
    numbers = node.numbers.copy()
    numbers.remove(a)
    numbers.remove(b)
    numbers.append(value)
    observation = " ".join(str(x) for x in numbers)
    return numbers, observation

def is_success(node):
    return len(node.numbers) == 1 and node.numbers[0] == 24

def select(root):
    if root.depth >= MAX_DEPTH or len(root.numbers) <= 1:
        return None
    if not root.children and root.expansions == 0:
        return root
    children = sorted(root.children, key=lambda x: x.uct(), reverse=True)
    for child in children:
        node = select(child)
        if node is not None:
            return node
    return None

def select_retry(root):
    nodes = [
        x for x in get_all_nodes(root)
        if x.depth < MAX_DEPTH and len(x.numbers) > 1
    ]
    if not nodes:
        return None
    return min(
        nodes,
        key=lambda x: (x.expansions, x.depth, -x.uct())
    )

def save_solution(node, memory):
    if memory is None or not is_success(node):
        return
    actions = node.actions
    while node is not None:
        suffix = actions[len(node.actions):]
        if suffix:
            memory["solutions"][state_key(node)] = tuple(suffix)
        node = node.parent

def replay_solution(node, memory, stats):
    if memory is None or len(node.numbers) <= 1:
        return None
    key = state_key(node)
    suffix = memory["solutions"].get(key)
    if suffix is None:
        return None
    if node.depth + len(suffix) > MAX_DEPTH:
        return None
    cur = node
    pending = []
    for action in suffix:
        result = step(cur, action)
        if result is None:
            memory["solutions"].pop(key, None)
            stats["invalid_cached_solutions"] += 1
            return None
        numbers, observation = result
        child = next(
            (
                x for x in cur.children
                if action_key(x.actions[-1]) == action_key(action)
            ),
            None
        )
        if child is None:
            child = Node(cur.question, cur, action, observation, numbers)
            child.value = 1.0
            pending.append((cur, child))
        cur = child
    if not is_success(cur):
        memory["solutions"].pop(key, None)
        stats["invalid_cached_solutions"] += 1
        return None
    for parent, child in pending:
        parent.children.append(child)
    cur.reward = 1.0
    return cur

def expand(node, memory, stats, n=N_ACTIONS):
    node.expansions += 1
    stats["expansions"] += 1
    key = state_key(node)
    seen = {action_key(x.actions[-1]) for x in node.children}
    counts = (
        memory["actions"].setdefault(key, Counter())
        if memory is not None else Counter()
    )
    candidates = [
        a for a, _ in counts.most_common()
        if a not in seen and step(node, a) is not None
    ][:n]
    if candidates:
        stats["action_cache_hits"] += 1
        stats["cached_action_candidates"] += len(candidates)
    else:
        actions = generate_actions(node, n, stats)
        new_counts = Counter(action_key(action) for action in actions)
        counts.update(new_counts)
        candidates = [a for a in new_counts if a not in seen]
    total = sum(counts.values())
    children = []
    for action in candidates:
        result = step(node, action)
        if result is None:
            continue
        numbers, observation = result
        child = Node(node.question, node, action, observation, numbers)
        child.sc_score = counts[action] / total
        if len(numbers) == 1:
            child.reward = int(numbers[0] == 24)
            child.lm_score = child.reward
            child.value = child.reward
        node.children.append(child)
        children.append(child)
    for child in children:
        if is_success(child):
            return [child]
        terminal = replay_solution(child, memory, stats)
        if terminal is not None:
            return [terminal]
    for child in children:
        if len(child.numbers) > 1:
            child.value = (
                LAMBDA * evaluate(child, memory, stats)
                + (1 - LAMBDA) * child.sc_score
            )
    return children

def simulate(node, memory, stats):
    cur = node
    while len(cur.numbers) > 1 and cur.depth < MAX_DEPTH:
        terminal = replay_solution(cur, memory, stats)
        if terminal is not None:
            return terminal, 1
        children = expand(cur, memory, stats, n=N_ACTIONS)
        if not children:
            cur.reward = 0.0
            return cur, 0
        cur = max(children, key=lambda x: x.value)
    reward = int(is_success(cur))
    cur.reward = reward
    return cur, reward

def bp(node, reward):
    while node is not None:
        node.update(reward)
        node = node.parent

def save_failure(node, memory):
    if memory is None:
        return
    while node.parent is not None:
        key = (state_key(node.parent), action_key(node.actions[-1]))
        memory["failures"][key] += 1
        node = node.parent

def get_all_nodes(root):
    nodes = [root]
    for child in root.children:
        nodes.extend(get_all_nodes(child))
    return nodes

def solve(question, memory, stats):
    root = Node(question)
    best = None
    for _ in range(K):
        node = select(root)
        if node is None:
            node = select_retry(root)
            if node is None:
                break
            stats["retry_expansions"] += 1
        start = time.perf_counter()
        terminal, reward = simulate(node, memory, stats)
        bp(terminal, reward)
        stats["simulation_time"] += time.perf_counter() - start
        stats["simulations"] += 1
        if reward == 1:
            save_solution(terminal, memory)
            best = terminal
            break
        save_failure(terminal, memory)
    nodes = get_all_nodes(root)
    if best is None:
        suc = [x for x in nodes if is_success(x)]
        if suc:
            best = max(suc, key=lambda x: x.value)
            save_solution(best, memory)
        else:
            best = max(nodes, key=lambda x: x.value)
    stats["tree_nodes"] = len(nodes)
    stats["unique_states"] = len({state_key(x) for x in nodes})
    return best, int(is_success(best))

def new_stats():
    return Counter({key: 0 for key in (
        "llm_calls", "action_calls", "value_calls",
        "llm_time", "action_time", "value_time",
        "prompt_tokens", "completion_tokens", "usage_reported_calls",
        "invalid_action_responses", "invalid_value_responses", "value_fallbacks",
        "action_cache_hits", "cached_action_candidates", "value_cache_hits",
        "invalid_cached_solutions", "expansions", "retry_expansions",
        "simulations", "simulation_time", "tree_nodes", "unique_states"
    )})

def average(total, count):
    return total / count if count else None

def encode_state(key):
    return " ".join(str(x) for x in key)

def decode_state(key):
    return tuple(Fraction(x) for x in key.split())

def dump_memory(memory):
    if memory is None:
        return None
    return {
        "actions": {
            encode_state(k): dict(v)
            for k, v in memory["actions"].items()
        },
        "values": memory["values"],
        "solutions": {
            encode_state(k): list(v)
            for k, v in memory["solutions"].items()
        },
        "failures": [
            [encode_state(k), action, count]
            for (k, action), count in memory["failures"].items()
        ]
    }

def load_memory(data):
    return {
        "actions": {
            decode_state(k): Counter(v)
            for k, v in data["actions"].items()
        },
        "values": data["values"],
        "solutions": {
            decode_state(k): tuple(v)
            for k, v in data["solutions"].items()
        },
        "failures": Counter({
            (decode_state(k), action): count
            for k, action, count in data["failures"]
        })
    }

def atomic_write(path, data):
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

def read_data():
    with open(DATA_PATH, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        data = [row for row in reader if row]
    for i, row in enumerate(data):
        if len(row) < 2 or len(row[1].split()) != 4:
            raise ValueError(f"Invalid dataset row {i + 1}: {row!r}")
        for x in row[1].split():
            Fraction(x)
    return data

def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()

def run_config(data, mode):
    return {
        "version": CHECKPOINT_VERSION,
        "mode": mode,
        "MAX_DEPTH": MAX_DEPTH,
        "K": K,
        "LAMBDA": LAMBDA,
        "N_ACTIONS": N_ACTIONS,
        "VALUE_RETRIES": VALUE_RETRIES,
        "MODEL": MODEL,
        "endpoint_hash": digest(BASE_URL),
        "prompt_hash": digest([cot_prompt, value_prompt, 0.5, 4096]),
        "dataset_hash": digest(data),
        "dataset_size": len(data)
    }

def load_checkpoint(path, config, data, mode):
    if not os.path.exists(path):
        return [], new_memory() if mode == "memo" else None
    with open(path, "r", encoding="utf-8") as f:
        checkpoint = json.load(f)
    if checkpoint["config"] != config:
        raise ValueError(
            f"{path}: model, dataset or search settings changed. "
            "Move the old checkpoint and result files before starting a new run."
        )
    result = checkpoint["results"]
    if not isinstance(result, list) or len(result) > len(data):
        raise ValueError(f"Invalid results in {path}")
    seen = set()
    for res in result:
        i = res["task_index"]
        if (
            not isinstance(i, int)
            or i < 0
            or i >= len(data)
            or i in seen
            or res["task_id"] != data[i][0]
            or res["question"] != data[i][1]
            or res["score"] not in (0, 1)
        ):
            raise ValueError(f"Checkpoint task mismatch at index {i}: {path}")
        seen.add(i)
    result.sort(key=lambda x: x["task_index"])
    if mode == "memo":
        memory = load_memory(checkpoint["memory"])
    else:
        if checkpoint["memory"] is not None:
            raise ValueError("Baseline checkpoint must not contain memory.")
        memory = None
    return result, memory

def summarize(result, config):
    total_stats = new_stats()
    for res in result:
        total_stats.update({k: res[k] for k in new_stats()})
    score = sum(res["score"] for res in result)
    total_time = sum(res["time"] for res in result)
    total_tokens = (
        total_stats["prompt_tokens"] + total_stats["completion_tokens"]
    )
    return {
        "mode": config["mode"],
        "score": score,
        "accuracy": average(score, len(result)),
        "num_tasks": len(result),
        "dataset_size": config["dataset_size"],
        "completed": len(result) == config["dataset_size"],
        "total_time": total_time,
        "avg_time": average(total_time, len(result)),
        "avg_llm_calls": average(total_stats["llm_calls"], len(result)),
        "avg_llm_time": average(total_stats["llm_time"], total_stats["llm_calls"]),
        "avg_action_time": average(total_stats["action_time"], total_stats["action_calls"]),
        "avg_value_time": average(total_stats["value_time"], total_stats["value_calls"]),
        "avg_simulation_time": average(total_stats["simulation_time"], total_stats["simulations"]),
        "total_tokens": total_tokens,
        "avg_prompt_tokens": average(total_stats["prompt_tokens"], len(result)),
        "avg_completion_tokens": average(total_stats["completion_tokens"], len(result)),
        "avg_total_tokens": average(total_tokens, len(result)),
        "token_usage_coverage": average(total_stats["usage_reported_calls"], total_stats["llm_calls"]),
        "within_task_state_repeat_rate": (
            1 - total_stats["unique_states"] / total_stats["tree_nodes"]
        ) if total_stats["tree_nodes"] else None,
        "config": config,
        **dict(total_stats)
    }

def run(mode, data):
    os.makedirs(RESULT_DIR, exist_ok=True)
    result_path = os.path.join(RESULT_DIR, f"24_{mode}.json")
    checkpoint_path = os.path.join(RESULT_DIR, f"24_{mode}.checkpoint.json")
    config = run_config(data, mode)
    result, memory = load_checkpoint(checkpoint_path, config, data, mode)
    print(f"[{mode}] Resume: {len(result)}/{len(data)} completed", flush=True)
    atomic_write(result_path, [summarize(result, config), *result])

    completed = {res["task_index"] for res in result}
    for i, item in enumerate(data):
        if i in completed:
            continue
        task_id, question = item[:2]
        print(
            f"[{mode}] {i + 1}/{len(data)}  {task_id}  "
            f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            flush=True
        )
        start = time.perf_counter()
        stats = new_stats()
        best, task_score = solve(question, memory, stats)
        elapsed = time.perf_counter() - start
        total_tokens = stats["prompt_tokens"] + stats["completion_tokens"]
        res = {
            "task_index": i,
            "task_id": task_id,
            "question": question,
            "score": task_score,
            "actions": best.actions,
            "observations": best.observations,
            "final_numbers": [str(x) for x in best.numbers],
            "status": "passed" if task_score else "failed",
            "time": elapsed,
            "avg_llm_time": average(stats["llm_time"], stats["llm_calls"]),
            "avg_simulation_time": average(stats["simulation_time"], stats["simulations"]),
            "total_tokens": total_tokens,
            "avg_tokens_per_call": average(total_tokens, stats["llm_calls"]),
            "memory_sizes": {
                name: len(entries) for name, entries in memory.items()
            } if memory is not None else {},
            **dict(stats)
        }
        result.append(res)
        completed.add(i)
        result.sort(key=lambda x: x["task_index"])
        atomic_write(checkpoint_path, {
            "config": config,
            "results": result,
            "memory": dump_memory(memory)
        })
        atomic_write(result_path, [summarize(result, config), *result])
        print(
            f"[{mode}] {res['status']} | Task: {task_id} | "
            f"Time: {elapsed:.3f}s | "
            f"LLM calls: {stats['llm_calls']} | "
            f"Tokens(in/out/total): {stats['prompt_tokens']}/"
            f"{stats['completion_tokens']}/{total_tokens} | "
            f"Usage: {stats['usage_reported_calls']}/{stats['llm_calls']}",
            flush=True
        )

    r = summarize(result, config)
    print(
        f"[{mode}] Accuracy: {r['accuracy']}  "
        f"Avg time: {r['avg_time']}s  "
        f"Avg LLM calls: {r['avg_llm_calls']}  "
        f"Tokens(in/out/total): {r['prompt_tokens']}/"
        f"{r['completion_tokens']}/{r['total_tokens']}  "
        f"Avg tokens/task: {r['avg_total_tokens']}  "
        f"Usage: {r['usage_reported_calls']}/{r['llm_calls']}",
        flush=True
    )

def worker(mode, data):
    try:
        run(mode, data)
    except KeyboardInterrupt:
        print(f"[{mode}] Interrupted. Completed tasks are saved.", flush=True)
        raise SystemExit(130)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["both", "baseline", "memo"],
        default="both"
    )
    args = parser.parse_args()
    data = read_data()
    modes = ["baseline", "memo"] if args.mode == "both" else [args.mode]
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=worker, args=(mode, data), name=mode)
        for mode in modes
    ]
    started = []
    try:
        for p in processes:
            p.start()
            started.append(p)
        for p in started:
            p.join()
    except KeyboardInterrupt:
        for p in started:
            if p.is_alive():
                p.terminate()
        for p in started:
            p.join()
        print("Interrupted. Run the same command to resume.", flush=True)
        return 130
    except BaseException:
        for p in started:
            if p.is_alive():
                p.terminate()
        for p in started:
            p.join()
        raise
    failed = [p.name for p in started if p.exitcode != 0]
    if failed:
        print(
            "Incomplete workers:",
            ", ".join(failed),
            ". Run again to resume.",
            flush=True
        )
        return 1
    return 0

if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())