import dotenv
import os
import json
from openai import OpenAI
import httpx2
import csv
import re
import sympy

std_prompt = """
Use numbers and basic arithmetic operations (+ - * /) to obtain 24.
Input: 4 4 6 8
Answer: (4 + 8) * (6 - 4) = 24
Input: 2 9 10 12
Answer: 2 * 12 * (10 - 9) = 24
Input: 4 9 10 13
Answer: (13 - 9) * (10 - 4) = 24
Input: 1 4 8 8
Answer: (8 / 4 + 1) * 8 = 24
Input: 5 5 5 9
Answer: 5 + 5 + 5 + 9 = 24
Input: {input}
"""

dotenv.load_dotenv()
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL = os.getenv("MODEL")

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    http_client=httpx2.Client(trust_env=False),
    timeout=120.0,
    max_retries=3
)

def extract_answer(text):
    matches = re.findall(r"Answer:\s*([^\r\n]+)", text, re.IGNORECASE)
    if not matches:
        return None
    return matches[-1].split("=")[0].strip()

# print(len(data))
with open(r"data\Game of 24\24_extract.csv", "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    header = next(reader)
    data = list(reader)

# print(data[0], type(data[0]))

score = 0
result = []

for item in data:
    task_id = item[0]
    question = item[1]
    res = {
        "task_id": task_id,
        "question": question,
    }
    prompt = std_prompt.format(input=question)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        stream=False,
    )
    answer = response.choices[0].message.content
    # print(answer)
    answer = extract_answer(answer)
    res["answer"] = answer
    from datetime import datetime
    print(task_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    # print(answer) 
    try:
        t = sympy.simplify(answer)
        if t == 24:
            score += 1
            res["score"] = 1
        else:
            res["score"] = 0
    except:
        res["score"] = 0
    result.append(res)
    print(res["score"])

r = {
    "score": score,
    "accuracy": score / len(data),
}
result.insert(0, r)

with open(r"base\result\24.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=4)