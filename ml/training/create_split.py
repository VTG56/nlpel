
from pathlib import Path
import json
import random

DATASET_DIR = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "semeval2020"
    / "datasets"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "splits"

SEED = 42
TRAIN_RATIO = 0.8

# Collect article IDs
article_files = sorted(
    (DATASET_DIR / "train-articles").glob("article*.txt")
)

article_ids = [
    file.stem.replace("article", "")
    for file in article_files
]

# Reproducible shuffle
rng = random.Random(SEED)
rng.shuffle(article_ids)

# Split at article level
split_index = round(len(article_ids) * TRAIN_RATIO)

train_ids = sorted(article_ids[:split_index])
val_ids = sorted(article_ids[split_index:])

# Save split manifest
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

split_data = {
    "seed": SEED,
    "train_ratio": TRAIN_RATIO,
    "train": train_ids,
    "validation": val_ids
}

output_file = OUTPUT_DIR / "article_split.json"

with output_file.open("w", encoding="utf-8") as f:
    json.dump(split_data, f, indent=4)

print("Dataset split created successfully!")
print(f"Total articles: {len(article_ids)}")
print(f"Training articles: {len(train_ids)}")
print(f"Validation articles: {len(val_ids)}")
print(f"Random seed: {SEED}")
print(f"Saved to: {output_file}")

# Verify no overlap
assert set(train_ids).isdisjoint(set(val_ids))
assert len(train_ids) + len(val_ids) == len(article_ids)

print("Overlap check: PASSED")
