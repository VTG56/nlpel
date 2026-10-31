import json
from collections import Counter
from pathlib import Path

ERROR_FILE = Path("../evaluation/error_analysis.json")

with open(ERROR_FILE, "r", encoding="utf-8") as f:
    errors = json.load(f)

false_positives = [
    e for e in errors
    if e["error_type"] == "false_positive"
]

word_counts = Counter()

for e in false_positives:
    word = e["incorrect_text"].strip().lower()

    if word:
        word_counts[word] += 1

print("Total false-positive regions:", len(false_positives))
print("\nTop 30 repeatedly flagged words:\n")

for word, count in word_counts.most_common(30):
    print(f"{word:<30} {count}")
from collections import Counter

article_counts = Counter(
    e["article_id"] for e in false_positives
)

print("\nTOP 15 ARTICLES WITH FALSE POSITIVES:\n")

for article_id, count in article_counts.most_common(15):
    print(f"{article_id:<20} {count}")
false_negatives = [
    e for e in errors
    if e["error_type"] == "false_negative"
]

fp_counts = Counter(e["article_id"] for e in false_positives)
fn_counts = Counter(e["article_id"] for e in false_negatives)

print("\nTOP 10 ARTICLES: FP vs FN\n")

for article_id, fp_count in fp_counts.most_common(10):
    print(
        f"{article_id:<15} "
        f"FP: {fp_count:<5} "
        f"FN: {fn_counts[article_id]}"
    )