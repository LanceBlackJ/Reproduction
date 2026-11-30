import os
import json
from openai import OpenAI
import dotenv
import math
import httpx2
import ast
import re
import subprocess
import sys

dotenv.load_dotenv()

with open(r"data\HumanEval\human-eval-v2-20210705.jsonl", "r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f if line.strip()]

API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL = os.getenv("MODEL")

MAX_DEPTH = 3
K = 3

PY_SIMPLE_CHAT_INSTRUCTION = "You are an AI that only responds with python code, NOT ENGLISH. You will be given a function signature and its docstring by the user. Write your full implementation (restate the function signature)."
USE_PYTHON_CODEBLOCK_INSTRUCTION = "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```"
PY_SELF_REFLECTION_FEW_SHOT = """Example 1:
    [function impl]:
    ```python
    def longest_subarray_with_sum_limit(nums: List[int], target: int) -> List[int]:
        n = len(nums)
        left, right = 0, 0
        max_length = 0
        current_sum = 0
        result = []
        while right < n:
            current_sum += nums[right]
            while current_sum > target:
                current_sum -= nums[left]
                left += 1
            if right - left + 1 >= max_length:
                max_length = right - left + 1
                result = nums[left:right+1]
            right += 1
        return result
    ```
    [unit test results]:
    Tests passing:
    assert longest_subarray_with_sum_limit([1, 2, 3, 4, 5], 8) == [1, 2, 3]
    assert longest_subarray_with_sum_limit([1, 2, 3, 4, 5], 15) == [1, 2, 3, 4, 5]
    assert longest_subarray_with_sum_limit([1, -1, 2, -2, 3, -3], 2) == [1, -1, 2, -2, 3]
    assert longest_subarray_with_sum_limit([], 10) == []
    assert longest_subarray_with_sum_limit([], 0) == []
    assert longest_subarray_with_sum_limit([], -5) == []  
    Tests failing:
    assert longest_subarray_with_sum_limit([5, 6, 7, 8, 9], 4) == [] # output: [5]
    [self-reflection]:
    The implementation failed the where no subarray fulfills the condition. The issue in the implementation is due to the use of >= instead of > in the condition to update the result. Because of this, it returns a subarray even when the sum is greater than the target, as it still updates the result when the current subarray length is equal to the previous longest subarray length. To overcome this error, we should change the condition to only update the result when the current subarray length is strictly greater than the previous longest subarray length. This can be done by replacing >= with > in the condition.

    Example 2:
    [function impl]:
    ```python
    def longest_subarray_with_sum_limit(nums: List[int], target: int) -> List[int]:
        n = len(nums)
        left, right = 0, 0
        max_length = 0
        current_sum = 0
        result = []
        while current_sum + nums[right] <= target:
            current_sum += nums[right]
            right += 1
        while right < n:
            current_sum += nums[right]
            while current_sum > target:
                current_sum -= nums[left]
                left += 1
            if right - left + 1 > max_length:
                max_length = right - left + 1
                result = nums[left:right+1]
            right += 1
        return result
    ```
    [unit test results]:
    Tests passing:
    assert longest_subarray_with_sum_limit([], 10) == []
    assert longest_subarray_with_sum_limit([], 0) == []
    assert longest_subarray_with_sum_limit([], -5) == []
    Tests failing:
    assert longest_subarray_with_sum_limit([1, 2, 3, 4, 5], 8) == [1, 2, 3] # output: list index out of range
    assert longest_subarray_with_sum_limit([1, 2, 3, 4, 5], 15) == [1, 2, 3, 4, 5] # output: list index out of range
    assert longest_subarray_with_sum_limit([5, 6, 7, 8, 9], 4) == [] # output: list index out of range
    assert longest_subarray_with_sum_limit([1, -1, 2, -2, 3, -3], 2) == [1, -1, 2, -2, 3] # output: list index out of range
    [self-reflection]:
    The implementation failed 4 out of the 7 test cases due to an IndexError. The issue stems from the while loop while current_sum + nums[right] <= target:, which directly accesses nums[right] without checking if right is within the bounds of the list. This results in a runtime error when right goes beyond the list length. To overcome this error, we need to add a bounds check for the right variable in the mentioned while loop. We can modify the loop condition to while right < len(nums) and current_sum + nums[right] <= target:. This change will ensure that we only access elements within the bounds of the list, thus avoiding the IndexError.
    END OF EXAMPLES
    """
PY_SELF_REFLECTION_CHAT_INSTRUCTION = "You are a Python programming assistant. You will be given a function implementation and a series of unit tests. Your goal is to write a few sentences to explain why your implementation is wrong as indicated by the tests. You will need this as a hint when you try again later. Only provide the few sentence description in your answer, not the implementation."
PY_IMPROVE_INSTRUCTION = "You are an AI Python assistant. You will be given your previous implementation of a function, a series of unit tests results, and your self-reflection on your previous implementation. Write your full implementation (restate the function signature)."

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    http_client=httpx2.Client(trust_env=False),
    timeout=120.0,
    max_retries=3
)

test_prompt = '''You are an AI coding assistant that can write unique, diverse, and intuitive unit tests for functions given the signature and docstring.

                Examples:
                func signature:
                def add3Numbers(x, y, z):
                    """ Add three numbers together.
                    This function takes three numbers as input and returns the sum of the three numbers.
                    """
                unit tests:
                assert add3Numbers(1, 2, 3) == 6
                assert add3Numbers(-1, 2, 3) == 4
                assert add3Numbers(1, -2, 3) == 2
                assert add3Numbers(1, 2, -3) == 0
                assert add3Numbers(-3, -2, -1) == -6
                assert add3Numbers(0, 0, 0) == 0
                '''

def call(sprompt, uprompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": sprompt},
            {"role": "user", "content": uprompt}
        ],
        max_tokens=4096,
        temperature=0.5
    )
    return response.choices[0].message.content

def generate_tests(prompt, n=6):
    uprompt = f"[func signature]:\n{prompt}\n\n[unit tests]:"
    for i in range(30):
        if i > 0:
            uprompt += "\nOnly output standalone Python assert statements, one per line. Do not use unittest or pytest."
        res = call(test_prompt, uprompt)
        print(res)
        tests = []
        for line in res.splitlines():
            line = line.strip()
            if not line.startswith("assert "):
                continue
            try:
                ast.parse(line)
            except:
                continue
            if line not in tests:
                tests.append(line)
        if tests:
            return tests[:n]
    raise ValueError("生成测试失败")

def generate_code(prompt):
    res = call(PY_SIMPLE_CHAT_INSTRUCTION + "\n" + USE_PYTHON_CODEBLOCK_INSTRUCTION, prompt)
    match = re.search(r"```(?:python)?\s*\n(.*?)```", res, re.S)
    return match.group(1).strip() if match else res.strip()

def improve_code(prompt, node, memory):
    uprompt = (
        prompt
        + "\n\n" + mem(memory)
        + "\n\n[previous impl]:\n" + node.code
        + "\n\n[unit test results from previous impl]:\n" + node.feedback
        + "\n\n[reflection on previous impl]:\n" + node.reflection
        + "\n\n[improved impl]:\n"
    )
    res = call(PY_IMPROVE_INSTRUCTION + "\n" + USE_PYTHON_CODEBLOCK_INSTRUCTION, uprompt)
    match = re.search(r"```(?:python)?\s*(.*?)```", res, re.S)
    return match.group(1).strip() if match else res.strip()

class Node:
    def __init__(self, code="", parent=None):
        self.code = code
        self.parent = parent
        self.children = []
        self.depth = 0 if parent is None else parent.depth + 1

        self.visits = 1
        self.value = 0
        self.reward = 0.0

        self.feedback = ""
        self.reflection = ""

    def uct(self, w=1.0):
        if self.visits == 0:
            return self.value
        return self.value + w * math.sqrt(math.log(self.parent.visits) / self.visits)

    def update(self, reward):
        self.visits += 1
        self.value = (self.value * (self.visits - 1) + reward) / self.visits
    

def select(root):
    if root.depth >= MAX_DEPTH:
        return None
    if not root.children:
        return root
    children = sorted(root.children, key=lambda x: x.uct(), reverse=True)
    for child in children:
        node = select(child)
        if node is not None:
            return node
    return None

def execute(code, tests):
    passed, failed = [], []
    for test in tests:
        try:
            script = code + "\n" + test
            subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,timeout=5, check=True)
            passed.append(test)
        except subprocess.CalledProcessError as e:
            failed.append(test + " # output: " + e.stderr.strip())
        except subprocess.TimeoutExpired:
            failed.append(test + " # output: Timeout")
    reward = len(passed) / len(tests)
    feedback = "Tests passed: \n" + '\n'.join(passed) + "\nTests failed: \n" + '\n'.join(failed)
    return reward, feedback

def expand(node, prompt, tests, memory, n=5):
    for _ in range(n):
        code = improve_code(prompt, node, memory)
        child = Node(code, node)
        child.reward, child.feedback = execute(code, tests)
        child.value = child.reward
        if child.reward < 1.0:
            child.reflection = generate_reflection(child.code, child.feedback)
        node.children.append(child)
    return node.children

def generate_reflection(code, feedback):
    return call(
        PY_SELF_REFLECTION_CHAT_INSTRUCTION,
        PY_SELF_REFLECTION_FEW_SHOT 
            + "\n\n[function impl]:\n```python\n" + code + "\n```\n\n[unit test results]:\n"
            + feedback + "\n\n[self-reflection]:").strip()

def bp(node, reward):
    while node is not None:
        node.update(reward)
        node = node.parent

def get_traj(node):
    traj = []
    while node is not None:
        traj.append({
            "code": node.code,
            "feedback": node.feedback,
            "reflection": node.reflection,
        })
        node = node.parent
    return traj[::-1]

def mem(memory):
    context = []
    for i, traj in enumerate(memory):
        context.append(f"[Previous failed trajectory {i + 1}]")
        for j, state in enumerate(traj):
            context.append(
                f"[Step {j + 1}]\n"
                + "[function impl]:\n" + state["code"]
                + "\n[unit test results]:\n" + state["feedback"]
                + "\n[self-reflection]:\n" + state["reflection"]
            )
    return "\n\n".join(context)

def get_all_nodes(root):
    nodes = [root]
    for child in root.children:
        nodes.extend(get_all_nodes(child))
    return nodes

if __name__ == "__main__":
    score = 0
    result = []

    for item in data:
    # for item in data[:3]:
        memory = []
        prompt = item["prompt"]
        tests = generate_tests(prompt)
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
        icode = generate_code(prompt)
        root = Node(icode)
        root.reward, root.feedback = execute(icode, tests)
        root.value = root.reward
        if root.reward < 1:
            root.reflection = generate_reflection(icode, root.feedback)
            memory.append(get_traj(root))
        for k in range(K):
            node = select(root)
            if node is None:
                break
            children = expand(node, prompt, tests, memory)
            best_child = max(children, key=lambda x: x.uct())
            bp(best_child, best_child.reward)
            if best_child.reward < 1.0:
                memory.append(get_traj(best_child))
        best = max(get_all_nodes(root), key=lambda x: (x.value, x.reward))
        script = best.code + "\n" + item["test"] + f"\ncheck({funcname})"
        try:
            subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=10, check=True)
            res["score"] = 1
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            res["score"] = 0
        res["code"] = best.code
        res["status"] = "passed" if res["score"] else "failed"
        print(res["status"])
        score += res["score"]
        result.append(res)
    r = {
        "score": score,
        "accuracy": score / len(result),
    }
    result.insert(0, r)
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
    print("Accuracy:", r["accuracy"])
