
from pathlib import Path
from transformers import AutoTokenizer

BASE = Path(__file__).resolve().parent

DATASET = (
    BASE.parent / "datasets" / "semeval2020" / "datasets"
)

tokenizer = AutoTokenizer.from_pretrained(
    "microsoft/deberta-v3-base",
    use_fast=True
)

article_id = "111111111"

text = (
    DATASET / "train-articles"
    / f"article{article_id}.txt"
).read_text(encoding="utf-8")

# Read SI annotations
spans = []

with (DATASET / "train-task1-SI.labels").open(
    encoding="utf-8"
) as f:
    for line in f:
        parts = line.strip().split()

        if parts and parts[0] == article_id:
            _, start, end = parts
            spans.append((int(start), int(end)))

# Tokenize
encoding = tokenizer(
    text,
    return_offsets_mapping=True,
    truncation=False
)

offsets = encoding["offset_mapping"]
tokens = tokenizer.convert_ids_to_tokens(
    encoding["input_ids"]
)

labels = []

for start, end in offsets:

    # Special tokens have (0, 0)
    if start == end:
        labels.append(-100)
        continue

    # Binary propaganda classification
    is_propaganda = any(
        start < span_end and end > span_start
        for span_start, span_end in spans
    )

    labels.append(1 if is_propaganda else 0)

# Display results
print("Total tokens:", len(tokens))
print("Positive tokens:", labels.count(1))
print("Negative tokens:", labels.count(0))
print("Ignored tokens:", labels.count(-100))

print("\n--- TOKEN LABELS ---")

for token, offset, label in zip(tokens, offsets, labels):
    if label == -100:
        continue

    print(
        f"{token:25} "
        f"{str(offset):15} "
        f"{label}"
    )

assert len(tokens) == len(labels)

print("\nToken-label alignment: PASSED")
