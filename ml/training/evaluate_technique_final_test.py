import json
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


# ============================================================
# RHETORICLENS — HELD-OUT TECHNIQUE CLASSIFIER TEST
# ============================================================
# This script evaluates the selected balanced model exactly
# once on the article-level held-out test set.
# It does not train, tune thresholds, or modify checkpoints.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "processed" / "techniques_final"
SPLIT_FILE = BASE_DIR / "training" / "splits" / "article_split_final.json"

TEST_FILE = PROCESSED_DIR / "test.json"
LABEL_MAP_FILE = PROCESSED_DIR / "label_map.json"

MODEL_DIR = BASE_DIR / "models" / "deberta-technique-balanced" / "best"
OUTPUT_DIR = BASE_DIR / "evaluation" / "technique_test"

MAX_LENGTH = 256
TOKENIZE_BATCH_SIZE = 128
INFERENCE_BATCH_SIZE = 8
USE_FP16 = True


def normalize_article_id(value):
    value = str(value)
    return value[len("article"):] if value.startswith("article") else value


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


for path in (TEST_FILE, LABEL_MAP_FILE, SPLIT_FILE):
    require_file(path)

if not MODEL_DIR.exists():
    raise FileNotFoundError(f"Technique model checkpoint not found: {MODEL_DIR}")


# ------------------------------------------------------------
# Verify the held-out split
# ------------------------------------------------------------

with SPLIT_FILE.open("r", encoding="utf-8") as f:
    split = json.load(f)

train_ids = {normalize_article_id(x) for x in split["train"]}
validation_ids = {normalize_article_id(x) for x in split["validation"]}
test_ids = {normalize_article_id(x) for x in split["test"]}

if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
    raise ValueError("Article split overlap detected.")

with TEST_FILE.open("r", encoding="utf-8") as f:
    examples = json.load(f)

with LABEL_MAP_FILE.open("r", encoding="utf-8") as f:
    label_map = json.load(f)

label_map = {name: int(index) for name, index in label_map.items()}
num_labels = len(label_map)
id2label = {index: name for name, index in label_map.items()}

if sorted(id2label) != list(range(num_labels)):
    raise ValueError("Invalid label map: expected dense IDs from 0 to N-1.")

observed_test_articles = set()
true_labels = []

for index, example in enumerate(examples):
    article_id = normalize_article_id(example["article_id"])
    observed_test_articles.add(article_id)

    if article_id not in test_ids:
        raise ValueError(
            f"Test example {index} belongs to article {article_id}, "
            "which is not in the held-out test split."
        )

    technique = example["technique"]
    if technique not in label_map:
        raise ValueError(f"Unknown technique label: {technique}")

    if not str(example["text"]).strip() or not str(example["context"]).strip():
        raise ValueError(f"Empty text/context in test example {index}.")

    true_labels.append(label_map[technique])

if observed_test_articles & train_ids or observed_test_articles & validation_ids:
    raise ValueError("Test examples overlap with training or validation articles.")

print("=" * 68)
print("RHETORICLENS — FINAL TECHNIQUE CLASSIFIER TEST")
print("=" * 68)
print("Model:", MODEL_DIR)
print("Technique classes:", num_labels)
print("Held-out test articles:", len(test_ids))
print("Test articles represented in annotations:", len(observed_test_articles))
print("Test examples:", len(examples))
print("Article overlap: NONE — VERIFIED")
print("No training or validation examples loaded.")


# ------------------------------------------------------------
# Device and tokenizer
# ------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = USE_FP16 and DEVICE.type == "cuda"

print("\nDevice:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
print("FP16:", USE_FP16)

print("\nLoading selected balanced technique checkpoint...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)

if not tokenizer.is_fast:
    raise RuntimeError("Fast tokenizer is required.")

model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(DEVICE)
model.eval()

if model.config.num_labels != num_labels:
    raise ValueError(
        f"Checkpoint has {model.config.num_labels} labels; "
        f"dataset label map has {num_labels}."
    )

print("Model loaded successfully.")


# ------------------------------------------------------------
# Tokenize span + context in the same order used for training
# ------------------------------------------------------------

all_input_ids = []
all_attention_masks = []
all_token_type_ids = []
has_token_type_ids = False

spans = [str(item["text"]) for item in examples]
contexts = [str(item["context"]) for item in examples]

print("\nTokenizing held-out test examples...")

for start in range(0, len(examples), TOKENIZE_BATCH_SIZE):
    end = min(start + TOKENIZE_BATCH_SIZE, len(examples))

    encoded = tokenizer(
        spans[start:end],
        contexts[start:end],
        max_length=MAX_LENGTH,
        truncation=True,
        padding="max_length",
        return_attention_mask=True,
    )

    all_input_ids.extend(encoded["input_ids"])
    all_attention_masks.extend(encoded["attention_mask"])

    if "token_type_ids" in encoded:
        has_token_type_ids = True
        all_token_type_ids.extend(encoded["token_type_ids"])

    print(f"  Tokenized {end}/{len(examples)}")


class TestDataset(Dataset):
    def __len__(self):
        return len(all_input_ids)

    def __getitem__(self, index):
        item = {
            "input_ids": torch.tensor(all_input_ids[index], dtype=torch.long),
            "attention_mask": torch.tensor(
                all_attention_masks[index], dtype=torch.long
            ),
        }
        if has_token_type_ids:
            item["token_type_ids"] = torch.tensor(
                all_token_type_ids[index], dtype=torch.long
            )
        return item


loader = DataLoader(
    TestDataset(),
    batch_size=INFERENCE_BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
)


# ------------------------------------------------------------
# Inference — no threshold selection or tuning
# ------------------------------------------------------------

predictions = []

print("\nEvaluating held-out test examples...")

with torch.inference_mode():
    processed = 0

    for batch in loader:
        batch = {
            key: value.to(DEVICE, non_blocking=True)
            for key, value in batch.items()
        }

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_FP16,
        ):
            outputs = model(**batch)

        batch_predictions = torch.argmax(outputs.logits, dim=-1)
        predictions.extend(batch_predictions.cpu().tolist())

        processed += len(batch_predictions)
        if processed % 100 < INFERENCE_BATCH_SIZE or processed == len(examples):
            print(f"  Evaluated {processed}/{len(examples)}")


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

label_ids = list(range(num_labels))
target_names = [id2label[i] for i in label_ids]

report_dict = classification_report(
    true_labels,
    predictions,
    labels=label_ids,
    target_names=target_names,
    output_dict=True,
    zero_division=0,
)

report_text = classification_report(
    true_labels,
    predictions,
    labels=label_ids,
    target_names=target_names,
    zero_division=0,
)

matrix = confusion_matrix(
    true_labels,
    predictions,
    labels=label_ids,
)

macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
    true_labels,
    predictions,
    labels=label_ids,
    average="macro",
    zero_division=0,
)

weighted_precision, weighted_recall, weighted_f1, _ = (
    precision_recall_fscore_support(
        true_labels,
        predictions,
        labels=label_ids,
        average="weighted",
        zero_division=0,
    )
)

accuracy = accuracy_score(true_labels, predictions)

print("\n" + "=" * 68)
print("FINAL HELD-OUT TECHNIQUE TEST RESULTS")
print("=" * 68)
print(f"Accuracy:          {accuracy:.4f}")
print(f"Macro precision:   {macro_precision:.4f}")
print(f"Macro recall:      {macro_recall:.4f}")
print(f"Macro F1:          {macro_f1:.4f}")
print(f"Weighted precision:{weighted_precision:.4f}")
print(f"Weighted recall:   {weighted_recall:.4f}")
print(f"Weighted F1:       {weighted_f1:.4f}")

print("\nPer-technique classification report:")
print(report_text)

print("\nConfusion matrix (rows=true, columns=predicted):")
print(matrix)


# ------------------------------------------------------------
# Save results and per-example predictions
# ------------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

result = {
    "model": str(MODEL_DIR),
    "selection": "best validation macro-F1 checkpoint from balanced-sampling experiment",
    "evaluation_split": "held-out test",
    "test_articles_in_split": len(test_ids),
    "test_articles_with_annotations": len(observed_test_articles),
    "test_examples": len(examples),
    "num_classes": num_labels,
    "accuracy": float(accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "weighted_precision": float(weighted_precision),
    "weighted_recall": float(weighted_recall),
    "weighted_f1": float(weighted_f1),
    "classification_report": report_dict,
    "confusion_matrix": matrix.tolist(),
    "label_map": label_map,
}

(OUTPUT_DIR / "technique_test_results.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8",
)

prediction_rows = []
for example, true_id, pred_id in zip(examples, true_labels, predictions):
    prediction_rows.append(
        {
            "article_id": normalize_article_id(example["article_id"]),
            "text": example["text"],
            "context": example["context"],
            "true_technique": id2label[true_id],
            "predicted_technique": id2label[pred_id],
            "correct": bool(true_id == pred_id),
        }
    )

(OUTPUT_DIR / "technique_test_predictions.json").write_text(
    json.dumps(prediction_rows, indent=2),
    encoding="utf-8",
)

(OUTPUT_DIR / "technique_test_report.txt").write_text(
    report_text,
    encoding="utf-8",
)

print("\nResults saved:", OUTPUT_DIR / "technique_test_results.json")
print("Predictions saved:", OUTPUT_DIR / "technique_test_predictions.json")
print("Text report saved:", OUTPUT_DIR / "technique_test_report.txt")
print("\nHELD-OUT TECHNIQUE TEST COMPLETE.")
print("Do not use these test results for further model tuning.")
