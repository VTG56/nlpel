import json
from collections import Counter
from pathlib import Path

ERROR_FILE = Path("../evaluation/error_analysis.json")

with open(ERROR_FILE, "r", encoding="utf-8") as f:
    errors = json.load(f)

article_id = "786527921"

article_errors = [
    e for e in errors
    if e["article_id"] == article_id
]

counts = Counter(e["error_type"] for e in article_errors)

print("Article:", article_id)
print("False positives:", counts["false_positive"])
print("False negatives:", counts["false_negative"])

print("\nFALSE POSITIVE EXAMPLES")
for e in article_errors:
    if e["error_type"] == "false_positive":
        print(
            f"\nText: {e['incorrect_text']}"
            f"\nContext: {e['context']}"
        )