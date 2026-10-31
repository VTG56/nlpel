
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

DATA_DIR = Path("ml/datasets/semeval2020/datasets/train-articles")
OUTPUT_FILE = Path("ml/training/splits/article_split_final.json")

SEED = 42

# Collect article IDs from the original training articles.
article_ids = sorted(
    path.stem for path in DATA_DIR.glob("*.txt")
)

if not article_ids:
    raise RuntimeError(f"No article files found in {DATA_DIR}")

# 70% training, 15% validation, 15% testing.
train_ids, temporary_ids = train_test_split(
    article_ids,
    test_size=0.30,
    random_state=SEED
)

validation_ids, test_ids = train_test_split(
    temporary_ids,
    test_size=0.50,
    random_state=SEED
)

# Verify that there is no article overlap.
assert not (set(train_ids) & set(validation_ids))
assert not (set(train_ids) & set(test_ids))
assert not (set(validation_ids) & set(test_ids))

split = {
    "seed": SEED,
    "train": sorted(train_ids),
    "validation": sorted(validation_ids),
    "test": sorted(test_ids)
}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE.write_text(
    json.dumps(split, indent=2),
    encoding="utf-8"
)

print("FINAL ARTICLE SPLIT CREATED")
print("----------------------------")
print(f"Total articles:     {len(article_ids)}")
print(f"Training:           {len(train_ids)}")
print(f"Validation:         {len(validation_ids)}")
print(f"Testing:            {len(test_ids)}")
print(f"Saved to: {OUTPUT_FILE}")
print("Article overlap:    None")
