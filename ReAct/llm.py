from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv()

MODEL = os.getenv("MODEL")  
BASE_URL = os.getenv("BASE_URL")
API_KEY = os.getenv("API_KEY")

class LLM:
    def __init__(self):
        self.model = MODEL
        self.client = OpenAI(
            base_url=BASE_URL,
            api_key=API_KEY,
            max_retries=10
        )

    def generate(self, prompt, thinking=False):
        response = self.client.completions.create(
            model=self.model,
            prompt=prompt.rstrip(),
            temperature=0,
            max_tokens=2048 if thinking else 128,
            stop=["\n"],
            frequency_penalty=0.0,
            presence_penalty=0.0
        )
        return response.choices[0].text.strip()
    