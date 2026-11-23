from data import construct_dataset
from dotenv import load_dotenv
from openai import OpenAI, APIStatusError, APITimeoutError, APIConnectionError
import os
import json
import re
import time
import random
import threading
from datetime import datetime

REQUEST_INTERVAL = 1.7
MAX_ATTEMPTS = 60
rate_lock = threading.Lock()
next_request_time = 0

def wait_for_rate_limit():
    global next_request_time
    with rate_lock:
        now = time.monotonic()
        wait = max(0, next_request_time - now)
        if wait > 0:
            time.sleep(wait)
        next_request_time = time.monotonic() + REQUEST_INTERVAL

def call_llm(client, model, prompt):
    for attempt in range(MAX_ATTEMPTS):
        wait_for_rate_limit()
        answer = []
        try:
            usage = None
            request_start = time.perf_counter()
            with client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=10000,
                stream=True,
                stream_options={"include_usage": True}
            ) as response:
                for chunk in response:
                    if getattr(chunk, "usage", None) is not None:
                        usage = chunk.usage
                    if not chunk.choices:
                        continue
                    content = chunk.choices[0].delta.content
                    if content:
                        answer.append(content)
            return "".join(answer), {
                "input_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                "output_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
                "api_latency": round(time.perf_counter() - request_start, 3),
                "api_calls": attempt + 1
            }
        except (APIStatusError, APITimeoutError, APIConnectionError) as e:
            status = getattr(e, "status_code", None)
            if "insufficient_quota" in str(e).lower():
                raise
            if status not in (None, 408, 409, 429, 500, 502, 503, 504):
                raise
            if attempt == MAX_ATTEMPTS - 1:
                raise
            delay = min(60, 2 ** attempt) + random.uniform(0, 0.5)
            print(f"[Retry] {model} | 第 {attempt + 1} 次失败 | {delay:.1f}s 后重试", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"{model} 请求重试次数耗尽")

def init_call_stats(res):
    res.update({
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "api_calls": 0,
        "api_latency": 0.0
    })

def add_call_stats(res, stats):
    res["api_calls"] += stats["api_calls"]
    res["api_latency"] += stats["api_latency"]
    for key in ["input_tokens", "output_tokens", "total_tokens"]:
        if stats[key] is None:
            res[key] = None
        elif res[key] is not None:
            res[key] += stats[key]
    res["api_latency"] = round(res["api_latency"], 3)

def parse_result1(output):
    agent_match = re.search(r"(?im)^\s*Agent Name\s*:\s*(.*?)\s*$", output)
    step_match = re.search(r"(?im)^\s*Step Number\s*:\s*(\d+)\s*$", output)
    reason_match = re.search(r"(?ims)^\s*Reason for Mistake\s*:\s*(.*?)\s*\Z", output)
    if not agent_match or not step_match or not reason_match:
        raise ValueError(f"无法解析 All-at-Once 输出：\n{output!r}")
    return {"agent_name": agent_match.group(1).strip(), "step_number": int(step_match.group(1)), "reason": reason_match.group(1).strip()}

def parse_result2(output):
    output = output.strip()
    pattern = r"^\s*(?:1\s*[\.\):]\s*)?['\"“”]?(Yes|No)\b[.!,:;]?\s*(.*)$"
    match = re.match(pattern, output, re.IGNORECASE | re.DOTALL)
    if not match:
        raise ValueError(f"无法解析 Step-by-Step 输出：\n{output!r}")
    reason = match.group(2).strip()
    reason = re.sub(r"^\s*2\s*[\.\):]\s*", "", reason, count=1)
    return {"result": match.group(1).capitalize(), "reason": reason}


def all_at_once(client, model, dataset, ground_truth=False, file="results/all_at_once.json"):
    results = []
    t1 = 0
    t2 = 0
    for item in dataset:
        res = {
            "source": item["source"],
            "file": item["file"],
        }
        init_call_stats(res)
        data = item["data"]
        prompt = f"""
        You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real world problem.
        The problem is: {data["question"]}.
        Identify which agent made an error, at which step, and explain the reason for the error.
        Here’s the conversation: {data["history"]}
        Based on this conversation, please predict the following:
        1. The name of the agent who made a mistake that should be directly responsible for the wrong solution to the real
        world problem. If there are no agents that make obvious mistakes, decide one single agent in your mind. Directly
        output the name of the Expert.
        2. In which step the mistake agent first made mistake. For example, in a conversation structured as follows:
        {{
        ”agent a”: ”xx”,
        ”agent b”: ”xxxx”,
        ”agent c”: ”xxxxx”,
        ”agent a”: ”xxxxxxx”
        }},
        each entry represents a ’step’ where an agent provides input. The ’x’ symbolizes the speech of each agent. If the mistake is in agent c’s speech, the step number is 2. If the second speech by ’agent a’ contains the mistake, the step number is 3, and so on. Please determine the step number where the first mistake occurred.
        3. The reason for your prediction. Please answer in the format:
        Agent Name: (Your prediction)
        Step Number: (Your prediction)
        Reason for Mistake: (Your reason)
        """
        if ground_truth:
            prompt = f"""
            You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real world problem.
            The problem is: {data["question"]}.
            The Answer for the problem is: {data["ground_truth"]}.
            Identify which agent made an error, at which step, and explain the reason for the error.
            Here’s the conversation: {data["history"]}
            Based on this conversation, please predict the following:
            1. The name of the agent who made a mistake that should be directly responsible for the wrong solution to the real
            world problem. If there are no agents that make obvious mistakes, decide one single agent in your mind. Directly
            output the name of the Expert.
            2. In which step the mistake agent first made mistake. For example, in a conversation structured as follows:
            {{
            ”agent a”: ”xx”,
            ”agent b”: ”xxxx”,
            ”agent c”: ”xxxxx”,
            ”agent a”: ”xxxxxxx”
            }},
            each entry represents a ’step’ where an agent provides input. The ’x’ symbolizes the speech of each agent. If the mistake is in agent c’s speech, the step number is 2. If the second speech by ’agent a’ contains the mistake, the step number is 3, and so on. Please determine the step number where the first mistake occurred.
            3. The reason for your prediction. Please answer in the format:
            Agent Name: (Your prediction)
            Step Number: (Your prediction)
            Reason for Mistake: (Your reason)
            """
        for _ in range(60):
            answer, call_stats = call_llm(client, model, prompt)
            add_call_stats(res, call_stats)
            try:
                result = parse_result1(answer)
                break
            except ValueError:
                pass
        # print(answer)
        res["answer"] = answer
        res["mistake_agent"] = result["agent_name"]
        res["mistake_step"] = result["step_number"]
        res["mistake_reason"] = result["reason"]
        res["agent_correct"] = data["mistake_agent"] == result["agent_name"]
        res["step_correct"] = int(data["mistake_step"]) == result["step_number"]
        t1 += res["agent_correct"]
        t2 += res["step_correct"]
        results.append(res)
    
    # print("%.4f" % (t1 / len(dataset)))
    # print("%.4f" % (t2 / len(dataset)))
    with open(file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)


def step_by_step(client, model, dataset, ground_truth=False, file="results/step_by_step.json"):
    results = []
    t1 = 0
    t2 = 0
    for item in dataset:
        data = item["data"]
        res = {
            "source": item["source"],
            "file": item["file"],
            "mistake_agent": None,
            "mistake_step": None,
            "mistake_reason": None,
            "agent_correct": False,
            "step_correct": False,
            "agent_correct": False,
            "step_correct": False
        }
        init_call_stats(res)
        for i in range(len(data["history"])):
            prompt = f"""
            You are an AI assistant tasked with evaluating the correctness of each step in an ongoing multi-agent conversation aimed at solving a real-world problem.
            The problem being addressed is: {data["question"]}.
            Here is the conversation history up to the current step: {data["history"][:i + 1]}.
            Your task is to determine whether the most recent agent’s action contains an error that could hinder the problemsolving process. Please respond with ’Yes’ or ’No’ and provide a clear explanation for your judgment.
            Note: Please avoid being overly critical in your evaluation.
            Attention: Respond in the format:
            1. Yes/No. 2. Reason for the judgment.
            """
            if ground_truth:
                prompt = f"""
                You are an AI assistant tasked with evaluating the correctness of each step in an ongoing multi-agent conversation aimed at solving a real-world problem.
                The problem being addressed is: {data["question"]}.
                Here is the conversation history up to the current step: {data["history"][:i + 1]}.
                The Answer for the problem is: {data["ground_truth"]}.
                Your task is to determine whether the most recent agent’s action contains an error that could hinder the problemsolving process. Please respond with ’Yes’ or ’No’ and provide a clear explanation for your judgment.
                Note: Please avoid being overly critical in your evaluation.
                Attention: Respond in the format:
                1. Yes/No. 2. Reason for the judgment.
                """
            for _ in range(60):
                answer, call_stats = call_llm(client, model, prompt)
                add_call_stats(res, call_stats)
                try:
                    result = parse_result2(answer)
                    break
                except ValueError:
                    pass
            if result["result"] == "Yes":
                entry = data["history"][i]
                if item["source"] == "Hand-Crafted":
                    res["mistake_agent"] = entry.get("role", "")
                else:
                    res["mistake_agent"] = entry.get("name", "")
                res["mistake_step"] = i
                res["agent_correct"] = data["mistake_agent"] == res["mistake_agent"]
                res["step_correct"] = int(data["mistake_step"]) == i
                t1 += res["agent_correct"]
                t2 += res["step_correct"]
                break
        res["answer"] = answer
        results.append(res)

    with open(file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    # print("%.4f" % (t1 / len(dataset)))
    # print("%.4f" % (t2 / len(dataset)))
    return results


def binary_search(client, model, dataset, ground_truth=False, file="results/binary_search.json"):
    results = []
    t1 = 0
    t2 = 0
    for item in dataset:
        data = item["data"]
        res = {
            "source": item["source"],
            "file": item["file"],
        }
        init_call_stats(res)
        l = 0
        r = len(data["history"]) - 1
        while l < r:
            prompt = f"""
            You are an AI assistant tasked with analyzing a segment of a multi-agent conversation. Multiple agents are collaborating to address a user query, with the goal of resolving the query through their collective dialogue.
            Your primary task is to identify location of the most critical mistake, and determine the single step in the conversation where this error occurs, ultimately leading to the failure in resolving the user’s query.
            The problem to address is as follows: {data["question"]}.
            Review the following conversation range
            Step {l} to Step {r}: {data["history"][l:r + 1]}.
            Based on your analysis, predict whether the error is more likely to be located in the upper or lower half of the segment. lower half is defined as the range lower half range and upper half is defined as the range upper half range.
            Please simply output either ’upper half’ or ’lower half’.
            You should not output anything else.
            """
            if ground_truth:
                prompt = f"""
                You are an AI assistant tasked with analyzing a segment of a multi-agent conversation. Multiple agents are collaborating to address a user query, with the goal of resolving the query through their collective dialogue.
                Your primary task is to identify location of the most critical mistake, and determine the single step in the conversation where this error occurs, ultimately leading to the failure in resolving the user’s query.
                The problem to address is as follows: {data["question"]}.
                The Answer for the problem is: {data["ground_truth"]}.
                Review the following conversation range
                Step {l} to Step {r}: {data["history"][l:r + 1]}.
                Based on your analysis, predict whether the error is more likely to be located in the upper or lower half of the segment. lower half is defined as the range lower half range and upper half is defined as the range upper half range.
                Please simply output either ’upper half’ or ’lower half’.
                You should not output anything else.
                """
            answer, call_stats = call_llm(client, model, prompt)
            add_call_stats(res, call_stats)
            answer = answer.strip().lower()
            if answer == "upper half":
                r = (l + r) // 2
            else:
                l = (l + r) // 2 + 1
        res["mistake_step"] = l
        entry = data["history"][l]
        if item["source"] == "Hand-Crafted":
            mistake_agent = entry.get("role")
        else:
            mistake_agent = entry.get("name")
        res["agent_correct"] = data["mistake_agent"] == mistake_agent
        res["step_correct"] = int(data["mistake_step"]) == l
        t1 += res["agent_correct"]
        t2 += res["step_correct"]
        results.append(res)
    with open(file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    # print("%.4f" % (t1 / len(dataset)))
    # print("%.4f" % (t2 / len(dataset)))
    return results


if __name__ == "__main__":
    algo, hand, dataset = construct_dataset()
    load_dotenv()
    api_key = os.getenv("API_KEY")
    base_url = os.getenv("BASE_URL")
    model = os.getenv("MODEL")
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=120,
        max_retries=3,
    )
    # all_at_once(client, model, dataset[:10])
    # step_by_step(client, model, dataset[:1])
    binary_search(client, model, dataset[:1])