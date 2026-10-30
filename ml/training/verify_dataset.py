import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "processed"

for filename in ["train.json", "validation.json"]:

    path = PROCESSED_DIR / filename

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"\nChecking {filename}")

    assert len(data) > 0, "Dataset is empty!"

    sample = data[0]

    assert len(sample["input_ids"]) == len(sample["labels"])
    assert len(sample["input_ids"]) == len(sample["attention_mask"])

    assert all(label in [-100, 0, 1] for label in sample["labels"])

    print("Chunks:", len(data))
    print("Input length:", len(sample["input_ids"]))
    print("Label length:", len(sample["labels"]))
    print("Article ID:", sample["article_id"])
    print("Validation: PASSED")

print("\nALL DATASET CHECKS PASSED!")