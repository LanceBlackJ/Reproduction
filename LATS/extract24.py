import csv
import random

with open(r"data\Game of 24\24.csv", "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    header = next(reader)
    data = list(reader)

data = random.sample(data, 50)
with open(r"data\Game of 24\24_extract.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(data)
    print(len(data))