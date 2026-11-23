import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL")
model = os.getenv("MODEL")
client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=30,
    max_retries=3,
)
print("调用模型")
response = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "你是一个专业的助手"},
        {"role": "user", "content": "你好"}
    ],
    max_tokens=1024,
    stream=True
)

answer = []
for chunk in response:
    if not chunk.choices:
        continue
    content = chunk.choices[0].delta.content
    if content:
        answer.append(content)
print("".join(answer))

