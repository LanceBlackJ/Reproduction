import dotenv
import os
from openai import OpenAI
import json
import re
import contextlib
import io
import httpx2
import subprocess
import sys

dotenv.load_dotenv()

with open(r"data\HumanEval\human-eval-v2-20210705.jsonl", "r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f if line.strip()]

API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL = os.getenv("MODEL")

def evaluate(code, test, funcname):
    script = code + "\n\n" + test + f"\n\ncheck({funcname})"
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, timeout=5
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print("Execution Timeout")
        return False

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    http_client=httpx2.Client(trust_env=False),
    timeout=120.0,
    max_retries=3
)

score = 0

result = []

for item in data:
    prompt = item["prompt"]
    task_id = item["task_id"]
    from datetime import datetime
    time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(task_id, time)
    funcname = item["entry_point"]
    canonical_solution = item["canonical_solution"]
    test = item["test"]
    funcs = {}
    exec(test, funcs)
    check = funcs["check"]
    res = {
        "task_id": task_id,
        "funcname": funcname,
        "score": 0,
        "code": "",
        "status": "",
    }
    # print(test)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": """
            You are an AI that only responds with python code, NOT ENGLISH.
            You will be given a function signature and its docstring by the user.
            Write your full implementation (restate the function signature).

            Use a Python code block to write your response.
            For example:
            ```python
            print('Hello world!')
            ```
            """},
            {"role": "user", "content": prompt}
        ],
        stream=False,
        # max_tokens=1024 * 16,
        # thinking=False,
        # extra_body={"chat_template_kwargs": {"enable_thinking": False}}
    )
    answer = response.choices[0].message.content or ""
    # print(answer)
    match = re.search(r"```[^\r\n]*\r?\n(.*?)```", answer, re.DOTALL)
    if match:
        code = match.group(1).strip()
        res["code"] = code
        # print(code)
        try:
            # with contextlib.redirect_stdout(io.StringIO()):
            #     exec(code, funcs)
            #     check(funcs[funcname])  
            script = code + "\n" + test + f"\ncheck({funcname})"
            subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=5, check=True)
        except subprocess.TimeoutExpired:
            print("Timeout")
            res["status"] = "Timeout"
        except subprocess.CalledProcessError:
            print("Failed")
            res["status"] = "Failed"
        else:
            print("Right")
            score += 1
            res["status"] = "Right"
            res["score"] = 1
        # print(score)
    else:
        print("Wrong!")
        res["status"] = "Wrong"
    result.append(res)

    print("-" * 100)
r = {
    "scores": score,
    "accuracy": score / len(data),
}
print(r)
result.insert(0, r)
with open(r"base\result\HumanEval.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=4)
