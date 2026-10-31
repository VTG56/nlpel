import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "semeval2020" / "datasets"
ARTICLES_DIR = DATASET_DIR / "train-articles"

SI_LABELS_FILE = DATASET_DIR / "train-task1-SI.labels"
SPLIT_FILE = (
    Path(__file__).resolve().parent
    / "splits"
    / "article_split_final.json"
)

OUTPUT_DIR = BASE_DIR / "processed" / "final"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "microsoft/deberta-v3-base"
MAX_LENGTH = 384
STRIDE = 64


# ============================================================
# LOAD AND VALIDATE FINAL ARTICLE SPLIT
# ============================================================

print("=" * 65)
print("RHETORICLENS — FINAL DATASET PREPARATION")
print("=" * 65)

if not SPLIT_FILE.exists():
    raise FileNotFoundError(f"Final split not found: {SPLIT_FILE}")

with SPLIT_FILE.open("r", encoding="utf-8") as f:
    split = json.load(f)

required_keys = {"train", "validation", "test"}
if not required_keys.issubset(split):
    raise ValueError(
        f"Split file must contain these keys: {sorted(required_keys)}"
    )

def normalize_article_id(value):
    """Normalize IDs from either '12345' or 'article12345' format."""
    article_id = str(value).strip()
    if article_id.startswith("article"):
        article_id = article_id[len("article"):]
    return article_id


train_ids = {normalize_article_id(value) for value in split["train"]}
val_ids = {normalize_article_id(value) for value in split["validation"]}
test_ids = {normalize_article_id(value) for value in split["test"]}

if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
    raise ValueError("Article leakage detected: the splits overlap.")

if not train_ids or not val_ids or not test_ids:
    raise ValueError("Train, validation, and test splits must all be non-empty.")

print(f"Training articles:   {len(train_ids)}")
print(f"Validation articles: {len(val_ids)}")
print(f"Test articles:       {len(test_ids)}")
print("Split overlap:       None")


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)

if not tokenizer.is_fast:
    raise RuntimeError("A fast tokenizer is required for offset mapping.")


# ============================================================
# LOAD PROPAGANDA SPANS
# ============================================================

print("\nLoading SI annotations...")
spans_by_article = {}

with SI_LABELS_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()

        if len(parts) != 3:
            continue

        article_id, start, end = parts
        spans_by_article.setdefault(str(article_id), []).append(
            (int(start), int(end))
        )

print(f"Articles with SI annotations: {len(spans_by_article)}")


# ============================================================
# TOKENIZE ONE ARTICLE AND CREATE TOKEN LABELS
# ============================================================

def tokenize_article(article_id, text, spans):
    encoded = tokenizer(
        text,
        max_length=MAX_LENGTH,
        truncation=True,
        stride=STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length"
    )

    chunks = []

    for chunk_index in range(len(encoded["input_ids"])):
        input_ids = encoded["input_ids"][chunk_index]
        attention_mask = encoded["attention_mask"][chunk_index]
        offsets = encoded["offset_mapping"][chunk_index]

        labels = []

        for start, end in offsets:
            # Special tokens and padding have empty offsets.
            if start == end:
                labels.append(-100)
                continue

            # A token is positive if it overlaps any SI span.
            # Overlapping annotation spans are naturally combined
            # for this binary identification task.
            is_propaganda = any(
                start < span_end and end > span_start
                for span_start, span_end in spans
            )

            labels.append(1 if is_propaganda else 0)

        chunks.append({
            "article_id": article_id,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        })

    return chunks


# ============================================================
# PREPARE TRAIN / VALIDATION / TEST DATASETS
# ============================================================

datasets = {
    "train": [],
    "validation": [],
    "test": []
}

stats = {
    name: Counter()
    for name in datasets
}

id_to_split = {}
for article_id in train_ids:
    id_to_split[article_id] = "train"
for article_id in val_ids:
    id_to_split[article_id] = "validation"
for article_id in test_ids:
    id_to_split[article_id] = "test"

found_ids = set()
article_files = sorted(ARTICLES_DIR.glob("*.txt"))
article_paths_by_id = {}

for article_file in article_files:
    article_id = normalize_article_id(article_file.stem)
    if article_id in article_paths_by_id:
        raise RuntimeError(
            f"Duplicate article ID after normalization: {article_id}"
        )
    article_paths_by_id[article_id] = article_file

print("\nProcessing articles...")
print(f"Article files found: {len(article_paths_by_id)}")

for article_number, (article_id, target_split) in enumerate(
    sorted(id_to_split.items()), start=1
):
    article_file = article_paths_by_id.get(article_id)
    if article_file is None:
        continue

    text = article_file.read_text(encoding="utf-8")
    spans = spans_by_article.get(article_id, [])

    chunks = tokenize_article(article_id, text, spans)

    datasets[target_split].extend(chunks)
    stats[target_split]["articles"] += 1
    stats[target_split]["chunks"] += len(chunks)
    stats[target_split]["annotated_articles"] += int(bool(spans))
    found_ids.add(article_id)

    if article_number % 50 == 0:
        print(f"Processed {article_number}/{len(id_to_split)} split articles...")


# Ensure that every ID in the split was found on disk.
missing_ids = set(id_to_split) - found_ids
if missing_ids:
    preview = ", ".join(sorted(missing_ids)[:10])
    raise FileNotFoundError(
        f"{len(missing_ids)} split article(s) were not found. "
        f"Examples: {preview}"
    )

# Check that the processed article counts match the split file.
for name, expected_ids in (
    ("train", train_ids),
    ("validation", val_ids),
    ("test", test_ids)
):
    if stats[name]["articles"] != len(expected_ids):
        raise RuntimeError(
            f"{name} article count mismatch: "
            f"expected {len(expected_ids)}, got {stats[name]['articles']}"
        )


# ============================================================
# SAVE THREE PROCESSED DATASETS
# ============================================================

for name, samples in datasets.items():
    output_file = OUTPUT_DIR / f"{name}.json"
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(samples, f)

    print(f"Saved {name}: {output_file}")


# ============================================================
# REPORT LABEL DISTRIBUTION AND DATASET COUNTS
# ============================================================

print("\n" + "=" * 65)
print("FINAL DATASET PREPARATION COMPLETE")
print("=" * 65)

for name in ("train", "validation", "test"):
    label_counts = Counter(
        label
        for chunk in datasets[name]
        for label in chunk["labels"]
        if label in (0, 1)
    )

    print(f"\n{name.upper()}")
    print(f"  Articles:              {stats[name]['articles']}")
    print(f"  Articles with SI:      {stats[name]['annotated_articles']}")
    print(f"  Chunks:                {stats[name]['chunks']}")
    print(f"  Non-propaganda tokens: {label_counts[0]}")
    print(f"  Propaganda tokens:     {label_counts[1]}")
    print(f"  Saved:                 {OUTPUT_DIR / (name + '.json')}")

print("\nArticle IDs processed exactly once.")
print("No article overlap between train, validation, and test.")
print("=" * 65)
