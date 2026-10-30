
from pathlib import Path
from collections import Counter
import json

BASE = Path(__file__).resolve().parent
DATASET = BASE.parent / "datasets" / "semeval2020" / "datasets"

with open(BASE / "splits" / "article_split.json", encoding="utf-8") as f:
    split = json.load(f)

def analyze(name, article_ids):
    article_set = set(article_ids)

    counts = Counter()
    total = 0

    path = DATASET / "train-task2-TC.labels"

    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts or parts[0] not in article_set:
                continue

            _, label, start, end = parts
            counts[label] += 1
            total += 1

    print(f"\n--- {name.upper()} ---")
    print("Articles:", len(article_ids))
    print("Total technique annotations:", total)

    for label, count in counts.most_common():
        print(f"{label:45} {count:5} ({count / total * 100:.2f}%)")

analyze("Training", split["train"])
analyze("Validation", split["validation"])
