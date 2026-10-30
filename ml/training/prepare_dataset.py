
import json
from pathlib import Path
from collections import Counter

from transformers import AutoTokenizer

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "semeval2020" / "datasets"
TRAIN_ARTICLES_DIR = DATASET_DIR / "train-articles"

SI_LABELS_FILE = DATASET_DIR / "train-task1-SI.labels"
SPLIT_FILE = Path(__file__).resolve().parent / "splits" / "article_split.json"

OUTPUT_DIR = BASE_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "microsoft/deberta-v3-base"

MAX_LENGTH = 384
STRIDE = 64

# --------------------------------------------------
# LOAD TOKENIZER
# --------------------------------------------------

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)

assert tokenizer.is_fast, "A fast tokenizer is required."

# --------------------------------------------------
# LOAD ARTICLE SPLIT
# --------------------------------------------------

with open(SPLIT_FILE, "r", encoding="utf-8") as f:
    split = json.load(f)

train_ids = set(split["train"])
val_ids = set(split["validation"])

print(f"Training articles: {len(train_ids)}")
print(f"Validation articles: {len(val_ids)}")

# --------------------------------------------------
# LOAD PROPAGANDA SPANS
# --------------------------------------------------

spans_by_article = {}

with open(SI_LABELS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()

        if len(parts) != 3:
            continue

        article_id, start, end = parts

        spans_by_article.setdefault(article_id, []).append(
            (int(start), int(end))
        )

print(f"Articles with annotations: {len(spans_by_article)}")
print("\nDEBUG — ID FORMATS")
print("Train ID sample:", repr(next(iter(train_ids))))
print("Train ID type:", type(next(iter(train_ids))))
print("Article filename sample:", repr(
    next(TRAIN_ARTICLES_DIR.glob("*.txt")).stem
))
print("Article ID type:", type(
    next(TRAIN_ARTICLES_DIR.glob("*.txt")).stem
))
# --------------------------------------------------
# GENERATE TOKEN LABELS
# --------------------------------------------------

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

        for (start, end) in offsets:

            # Special tokens and padding
            if start == end:
                labels.append(-100)
                continue

            # Positive if token overlaps any propaganda span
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

# --------------------------------------------------
# PROCESS ARTICLES
# --------------------------------------------------

train_chunks = []
val_chunks = []

stats = Counter()

for article_file in sorted(TRAIN_ARTICLES_DIR.glob("*.txt")):

    article_id = article_file.stem.replace("article", "", 1)

    if article_id not in train_ids and article_id not in val_ids:
        continue

    text = article_file.read_text(encoding="utf-8")

    spans = spans_by_article.get(article_id, [])

    chunks = tokenize_article(article_id, text, spans)

    if article_id in train_ids:
        train_chunks.extend(chunks)
        stats["train_articles"] += 1
        stats["train_chunks"] += len(chunks)

    else:
        val_chunks.extend(chunks)
        stats["val_articles"] += 1
        stats["val_chunks"] += len(chunks)

    stats["total_chunks"] += len(chunks)

# --------------------------------------------------
# SAVE DATASETS
# --------------------------------------------------

with open(OUTPUT_DIR / "train.json", "w", encoding="utf-8") as f:
    json.dump(train_chunks, f)

with open(OUTPUT_DIR / "validation.json", "w", encoding="utf-8") as f:
    json.dump(val_chunks, f)

# --------------------------------------------------
# REPORT
# --------------------------------------------------

print("\n========== DATASET PREPARATION COMPLETE ==========")

print(f"Training articles:   {stats['train_articles']}")
print(f"Validation articles: {stats['val_articles']}")

print(f"Training chunks:     {stats['train_chunks']}")
print(f"Validation chunks:   {stats['val_chunks']}")

print(f"Total chunks:        {stats['total_chunks']}")

print(f"\nTraining samples saved:   {OUTPUT_DIR / 'train.json'}")
print(f"Validation samples saved: {OUTPUT_DIR / 'validation.json'}")

print("\nSample label distribution:")

label_counts = Counter(
    label
    for chunk in train_chunks
    for label in chunk["labels"]
    if label != -100
)

print(f"Non-propaganda tokens (0): {label_counts[0]}")
print(f"Propaganda tokens (1):     {label_counts[1]}")

print("\n==================================================")
