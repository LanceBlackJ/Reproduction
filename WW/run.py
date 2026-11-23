import os
import json
from dotenv import load_dotenv
from algorithms import all_at_once, step_by_step, binary_search
import threading
from pathlib import Path
from openai import OpenAI
import traceback
from data import construct_dataset
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from datetime import datetime

load_dotenv()
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MAX_WORKERS = 10

MODELS = [
    "DeepSeek-V4-Flash-0731-W8A8",
    "GLM-4.6-W8A8",
    "Qwen3-8B",
    "Qwen3-32B",
]

METHODS = {
    "all_at_once": all_at_once,
    "step_by_step": step_by_step,
    "binary_search": binary_search
}

RESULT_DIR = Path("results")

local_data = threading.local()

def get_client():
    if not hasattr(local_data, "client"):
        local_data.client = OpenAI(
            api_key=API_KEY,
            base_url=BASE_URL,
            timeout=120,
            max_retries=0
        )
    return local_data.client

def is_completed(path):
    if not path.exists():
        return False
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(records, list) and len(records) == 1 and isinstance(records[0], dict) and "agent_correct" in records[0] and "step_correct" in records[0]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return False
    
def run_one(task):
    model, method_name, ground_truth, source, item = task
    output_file = RESULT_DIR / model / method_name / ("with_gt" if ground_truth else "no_gt") / source / f"{item['file']}.json"
    if is_completed(output_file):
        return "skipped", str(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        method = METHODS[method_name]
        start_time = datetime.now().astimezone().isoformat(timespec="seconds")
        start = time.perf_counter()
        method(get_client(), model, [item], ground_truth=ground_truth, file=str(output_file))
        sample_latency = time.perf_counter() - start
        end_time = datetime.now().astimezone().isoformat(timespec="seconds")

        records = json.loads(output_file.read_text(encoding="utf-8"))
        for record in records:
            record["start_time"] = start_time
            record["end_time"] = end_time
            record["sample_latency"] = round(sample_latency, 3)

        output_file.write_text(json.dumps(records, ensure_ascii=False, indent=4), encoding="utf-8")
        if not is_completed(output_file):
            raise RuntimeError("实验结束，但结果文件不完整")
        error_file = output_file.with_suffix(".error.txt")
        if error_file.exists():
            error_file.unlink()
        return "success", str(output_file)
    except Exception:
        error_file = output_file.with_suffix(".error.txt")
        error_file.write_text(traceback.format_exc(), encoding="utf-8")
        return "failed", str(error_file)

if __name__ == "__main__":
    algo, hand, dataset = construct_dataset()
    source_datasets = {
        "Algorithm-Generated": algo,
        "Hand-Crafted": hand
    }
    print("Algorithm-Generated:", len(algo))
    print("Hand-Crafted:", len(hand))
    print("Total:", len(dataset))
    tasks = []
    for model in MODELS:
        for method_name in METHODS:
            for ground_truth in [False, True]:
                for source, records in source_datasets.items():
                    for item in records:
                        tasks.append((model, method_name, ground_truth, source, item))
    total = len(tasks)
    print("开始实验\n")
    counts = {
        "success": 0,
        "skipped": 0,
        "failed": 0
    }
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(run_one, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            status, path = future.result()
            counts[status] += 1
            if index % 10 == 0 or index == total:
                print(
                    f"[{index}/{total}] "
                    f"Success={counts['success']} | "
                    f"Skipped={counts['skipped']} | "
                    f"Failed={counts['failed']}",
                    flush=True
                )
    print("\n实验全部结束")
    print("成功:", counts["success"])
    print("跳过:", counts["skipped"])
    print("失败:", counts["failed"])