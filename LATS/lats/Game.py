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
import csv
from fractions import Fraction
from collections import Counter

dotenv.load_dotenv()

with open(r"data\Game of 24\24_extract.csv", "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    header = next(reader)
    data = list(reader)

API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL = os.getenv("MODEL")

MAX_DEPTH = 3
K = 5
LAMBDA = 0.5
N_ACTIONS = 5

PY_SIMPLE_CHAT_INSTRUCTION = "You are an AI that only responds with python code, NOT ENGLISH. You will be given a function signature and its docstring by the user. Write your full implementation (restate the function signature)."
USE_PYTHON_CODEBLOCK_INSTRUCTION = "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```"
PY_SELF_REFLECTION_CHAT_INSTRUCTION = "You are a Python programming assistant. You will be given a function implementation and a series of unit tests. Your goal is to write a few sentences to explain why your implementation is wrong as indicated by the tests. You will need this as a hint when you try again later. Only provide the few sentence description in your answer, not the implementation."
PY_IMPROVE_INSTRUCTION = "You are an AI Python assistant. You will be given your previous implementation of a function, a series of unit tests results, and your self-reflection on your previous implementation. Write your full implementation (restate the function signature)."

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

def generate_actions(node, n=5):
    prompt = cot_prompt.format(input=node.question)
    prompt += "\nSteps:\n"
    for action, observation in zip(node.actions, node.observations):
        prompt += f"{action} (left: {observation})\n"
    actions = []
    for _ in range(n):
        response = call("", prompt)
        for line in response.splitlines():
            line = line.strip()
            if "=" not in line or line.lower().startswith("answer:"):
                continue
            line = re.sub(r"^(?:step\s*\d+\s*:\s*|\d+[.)]\s*)", "", line, flags=re.I)
            action = line.split("(left:", 1)[0].strip()
            if action and step(node, action) is not None:
                actions.append(action)
                break
    return actions

def generate_tests(prompt, n=5):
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

def evaluate(node):
    traj = []
    for i, (action, observation) in enumerate(zip(node.actions, node.observations)):
        traj.append(f"Action {i}: {action}\nObservation {i}: {observation}")
    traj = "\n\n".join(traj)
    if not traj:
        traj = "No action has been taken yet."
    uprompt = value_prompt.format(question=node.question, trajectory=traj, state=" ".join(str(x) for x in node.numbers))
    response = call("", uprompt)
    match = re.search(
        r"SCORE:\s*(10|[1-9])",
        response.strip()
    )
    if not match:
        raise ValueError("评估失败")
    score = int(match.group(1))
    node.lm_score = (score - 1) / 9.0
    return node.lm_score

class Node:
    def __init__(self, question, parent=None, action=None, observation=None, numbers=None):
        self.question = question
        self.parent = parent
        self.children = []
        self.depth = 0 if parent is None else parent.depth + 1

        self.actions = [] if self.parent is None else self.parent.actions.copy()
        self.observations = [] if self.parent is None else self.parent.observations.copy()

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
        self.value = 0
        self.reward = 0.0

        # self.feedback = ""
        self.lm_score = 0.0
        self.sc_score = 0.0
        self.reflection = ""

    def uct(self, w=1.0):
        if self.visits == 0:
            return self.value
        return self.value + w * math.sqrt(math.log(self.parent.visits) / self.visits)

    def update(self, reward):
        self.visits += 1
        self.value = (self.value * (self.visits - 1) + reward) / self.visits


def step(node, action):
    number = r"-?(?:\d+(?:\.\d+)?|\d+/\d+)"
    pattern = rf"\s*({number})\s*([+\-*/])\s*({number})\s*=\s*({number})\s*"
    match = re.fullmatch(pattern, action)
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

def select(root):
    if root.depth >= MAX_DEPTH or len(root.numbers) == 1:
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

def expand(node, prompt=None, tests=None, memory=None, n=5):
    actions = generate_actions(node, n)
    counts = Counter(re.sub(r"\s+", "", action) for action in actions)
    seen = set()
    for action in actions:
        key = re.sub(r"\s+", "", action)
        if key in seen:
            continue
        seen.add(key)
        result = step(node, action)
        if result is None:
            continue
        numbers, observation = result
        child = Node(node.question, node, action, observation, numbers)
        child.sc_score = counts[key] / len(actions)
        if len(numbers) == 1:
            child.reward = int(numbers[0] == 24)
            child.lm_score = child.reward
            child.value = child.reward
        else:
            child.lm_score = evaluate(child)
            child.value = LAMBDA * child.lm_score + (1 - LAMBDA) * child.sc_score
        node.children.append(child)
    return node.children

def simulate(node):
    cur = node
    while(len(cur.numbers) > 1 and cur.depth < MAX_DEPTH):
        children = expand(cur, n=N_ACTIONS)
        if not children:
            cur.reward = 0.0
            return cur, 0.0
        cur = max(children, key=lambda x: x.uct())
    reward = int(len(cur.numbers) == 1 and cur.numbers[0] == 24)
    cur.reward = reward
    return cur, reward

def bp(node, reward):
    while node is not None:
        node.update(reward)
        node = node.parent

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
        task_id = item[0]
        question = item[1]
        from datetime import datetime
        time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(task_id, time)
        res = {
            "task_id": task_id,
            "score": 0,
            "code": "",
            "status": "",
        }
        root = Node(question)
        for k in range(K):
            node = select(root)
            if node is None:
                break
            terminal, reward = simulate(node)
            bp(terminal, reward)
        nodes = get_all_nodes(root)
        suc = [x for x in nodes if len(x.numbers) == 1 and x.numbers[0] == 24]
        if suc:
            best = max(suc, key=lambda x: x.value)
            task_score = 1
        else:
            best = max(nodes, key=lambda x: x.value)
            task_score = 0
        res = {
            "task_id": task_id,
            "question": question,
            "score": task_score,
            "actions": best.actions,
            "observations": best.observations,
            "final_numbers": [str(x) for x in best.numbers],
            "status": "passed" if task_score else "failed"
        }
        print(res["status"])
        score += task_score
        result.append(res)
    r = {
        "score": score,
        "accuracy": score / len(result),
    }
    result.insert(0, r)
    with open(r"lats\result\24.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
    print("Accuracy:", r["accuracy"])
