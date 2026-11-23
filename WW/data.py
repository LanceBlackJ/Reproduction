import os
import json
from pathlib import Path

BASE_DIR = Path(r".\Who&When")

def load(algo):
    folder = BASE_DIR / algo
    res = []
    for file in sorted(folder.glob("*.json")):
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)
            res.append({
                "source": algo,
                "file": file.name,
                "data": data
            })
    return res


def construct_dataset():
    algo = load("Algorithm-Generated")
    hand = load("Hand-Crafted")
    dataset = algo + hand
    return algo, hand, dataset
# print(dataset)

