
from pathlib import Path
from transformers import AutoTokenizer

MODEL_NAME = "microsoft/deberta-v3-base"

BASE = Path(__file__).resolve().parent

DATASET = (
    BASE.parent
    / "datasets"
    / "semeval2020"
    / "datasets"
)

# Load fast tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)

assert tokenizer.is_fast, "A fast tokenizer is required!"

# Load sample article
article_id = "111111111"

article_path = (
    DATASET
    / "train-articles"
    / f"article{article_id}.txt"
)

text = article_path.read_text(encoding="utf-8")

# Load SI annotations for this article
spans = []

with (DATASET / "train-task1-SI.labels").open(
    encoding="utf-8"
) as f:
    for line in f:
        parts = line.strip().split()

        if parts and parts[0] == article_id:
            _, start, end = parts
            spans.append((int(start), int(end)))

# Tokenize without truncation
encoding = tokenizer(
    text,
    return_offsets_mapping=True,
    truncation=False
)

offsets = encoding["offset_mapping"]
tokens = tokenizer.convert_ids_to_tokens(
    encoding["input_ids"]
)

print("Tokenizer:", MODEL_NAME)
print("Total characters:", len(text))
print("Total tokens:", len(tokens))
print("Total propaganda spans:", len(spans))

for span_start, span_end in spans:
    print("\n" + "=" * 55)
    print("Original span:", repr(text[span_start:span_end]))
    print("Character offsets:", span_start, span_end)

    matched = []

    for token, (start, end) in zip(tokens, offsets):
        if start == end:
            continue

        if start < span_end and end > span_start:
            matched.append((token, start, end))

    print("\nMatching tokens:")

    for token, start, end in matched:
        print(
            f"{token:25} "
            f"{start:5}-{end:5} "
            f"{repr(text[start:end])}"
        )
