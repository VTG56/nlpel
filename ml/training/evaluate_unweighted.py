
import json
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
)

from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets" / "semeval2020" / "datasets"
ARTICLES_DIR = DATASET_DIR / "train-articles"

SI_LABELS_FILE = DATASET_DIR / "train-task1-SI.labels"

SPLIT_FILE = (
    Path(__file__).resolve().parent
    / "splits"
    / "article_split.json"
)

MODEL_DIR = BASE_DIR / "models" / "deberta-propaganda-unweighted" / "best"

OUTPUT_DIR = BASE_DIR / "evaluation" / "unweighted"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_LENGTH = 384
STRIDE = 64
BATCH_SIZE = 2

THRESHOLD = 0.35

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_FP16 = DEVICE.type == "cuda"


# ============================================================
# 2. INITIALIZATION
# ============================================================

print("=" * 65)
print("RHETORICLENS — UNWEIGHTED MODEL EVALUATION")
print("=" * 65)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("FP16:", USE_FP16)
print("Threshold:", THRESHOLD)


# ============================================================
# 3. LOAD VALIDATION ARTICLE IDS
# ============================================================

with open(SPLIT_FILE, "r", encoding="utf-8") as f:
    split = json.load(f)

validation_ids = split["validation"]

print("\nValidation articles:", len(validation_ids))


# ============================================================
# 4. LOAD GROUND-TRUTH SI ANNOTATIONS
# ============================================================

spans_by_article = {}

with open(SI_LABELS_FILE, "r", encoding="utf-8") as f:

    for line in f:

        parts = line.strip().split()

        if len(parts) != 3:
            continue

        article_id, start, end = parts

        spans_by_article.setdefault(
            article_id, []
        ).append((int(start), int(end)))

print("Articles with SI annotations:", len(spans_by_article))


# ============================================================
# 5. LOAD MODEL AND TOKENIZER
# ============================================================

print("\nLoading saved best model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    use_fast=True
)

assert tokenizer.is_fast, "Fast tokenizer is required."

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_DIR
)

model.to(DEVICE)
model.eval()

assert model.config.num_labels == 2

print("Model loaded successfully.")
print("Model directory:", MODEL_DIR)


# ============================================================
# 6. GENERATE CHARACTER-LEVEL GROUND TRUTH
# ============================================================

def create_ground_truth(text, spans):

    labels = np.zeros(len(text), dtype=np.int8)

    for start, end in spans:

        start = max(0, start)
        end = min(len(text), end)

        if start < end:
            labels[start:end] = 1

    return labels


# ============================================================
# 7. PREDICT ONE ARTICLE
# ============================================================

def predict_article(text):

    encoded = tokenizer(
        text,
        max_length=MAX_LENGTH,
        truncation=True,
        stride=STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length"
    )

    input_ids = encoded["input_ids"]
    attention_masks = encoded["attention_mask"]
    offsets = encoded["offset_mapping"]

    num_chunks = len(input_ids)

    # Sum of predicted propaganda probabilities
    # for every original character.
    probability_sum = np.zeros(
        len(text), dtype=np.float64
    )

    # Number of token predictions covering each character.
    coverage_count = np.zeros(
        len(text), dtype=np.int32
    )

    for batch_start in range(0, num_chunks, BATCH_SIZE):

        batch_end = min(
            batch_start + BATCH_SIZE,
            num_chunks
        )

        batch_ids = torch.tensor(
            input_ids[batch_start:batch_end],
            dtype=torch.long,
            device=DEVICE
        )

        batch_masks = torch.tensor(
            attention_masks[batch_start:batch_end],
            dtype=torch.long,
            device=DEVICE
        )

        with torch.inference_mode():

            if USE_FP16:
                autocast_context = torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                )
            else:
                autocast_context = nullcontext()

            with autocast_context:

                outputs = model(
                    input_ids=batch_ids,
                    attention_mask=batch_masks
                )

                probabilities = torch.softmax(
                    outputs.logits.float(),
                    dim=-1
                )[:, :, 1]

        probabilities = probabilities.cpu().numpy()

        # Map each token's probability to its original
        # character positions.
        for local_index, chunk_index in enumerate(
            range(batch_start, batch_end)
        ):

            token_probabilities = probabilities[local_index]

            for token_index, (start, end) in enumerate(
                offsets[chunk_index]
            ):

                # Ignore special tokens and padding.
                if start == end:
                    continue

                start = max(0, start)
                end = min(len(text), end)

                if start >= end:
                    continue

                probability = float(
                    token_probabilities[token_index]
                )

                probability_sum[start:end] += probability
                coverage_count[start:end] += 1

    # Average probabilities from overlapping chunks.
    character_probabilities = np.zeros(
        len(text), dtype=np.float32
    )

    covered = (
    (coverage_count > 0)
    & np.fromiter(
        (not ch.isspace() for ch in text),
        dtype=bool,
        count=len(text)
    )
)

    character_probabilities[covered] = (
        probability_sum[covered]
        / coverage_count[covered]
    )

    return character_probabilities, covered, num_chunks


# ============================================================
# 8. EVALUATE ALL VALIDATION ARTICLES
# ============================================================

all_predictions = []
all_ground_truth = []
all_probabilities = []

total_characters = 0
total_covered_characters = 0
total_chunks = 0

article_results = []
error_examples = []

print("\nStarting article-level evaluation...\n")
for article_number, article_id in enumerate(
    validation_ids, start=1
):

    article_path = ARTICLES_DIR / f"article{article_id}.txt"

    if not article_path.exists():
        raise FileNotFoundError(
            f"Missing article: {article_path}"
        )

    text = article_path.read_text(encoding="utf-8")

    spans = spans_by_article.get(article_id, [])

    ground_truth = create_ground_truth(
        text, spans
    )

    probabilities, covered, num_chunks = predict_article(
        text
    )

    predictions = (
        probabilities >= THRESHOLD
    ).astype(np.int8)

    # Evaluate only characters represented by actual
    # tokenizer tokens. Whitespace/uncovered characters
    # are excluded.
    valid_ground_truth = ground_truth[covered]
    valid_predictions = predictions[covered]

    # Identify incorrect predictions at the character level.
    false_positive_mask = (
        (predictions == 1)
        & (ground_truth == 0)
        & covered
    )

    false_negative_mask = (
        (predictions == 0)
        & (ground_truth == 1)
        & covered
    )

    def extract_error_examples(mask, error_type):
        indices = np.where(mask)[0]

        if len(indices) == 0:
            return

        # Group consecutive incorrect characters into regions.
        groups = np.split(
            indices,
            np.where(np.diff(indices) > 1)[0] + 1
        )

        for group in groups:
            start = int(group[0])
            end = int(group[-1]) + 1

            # Ignore very short error regions.
            if end - start < 5:
                continue

            context_start = max(0, start - 100)
            context_end = min(len(text), end + 100)

            error_examples.append({
                "article_id": article_id,
                "error_type": error_type,
                "start": start,
                "end": end,
                "incorrect_text": text[start:end],
                "mean_propaganda_probability": float(
                    np.mean(probabilities[start:end])
                ),
                "context": text[context_start:context_end]
            })

    extract_error_examples(
        false_positive_mask,
        "false_positive"
    )

    extract_error_examples(
        false_negative_mask,
        "false_negative"
    )

    all_ground_truth.extend(
        valid_ground_truth.tolist()
    )

    all_probabilities.extend(
        probabilities[covered].tolist()
    )

    total_characters += sum(not ch.isspace() for ch in text)
    total_covered_characters += int(covered.sum())
    total_chunks += num_chunks

    article_results.append({
        "article_id": article_id,
        "characters": len(text),
        "covered_characters": int(covered.sum()),
        "chunks": num_chunks,
        "ground_truth_positive": int(
            valid_ground_truth.sum()
        ),
        "predicted_positive": int(
            valid_predictions.sum()
        )
    })

    if article_number % 10 == 0 or article_number == len(validation_ids):

        print(
            f"Processed {article_number}/{len(validation_ids)} "
            f"articles"
        )


# ============================================================
# 9. CALCULATE METRICS
# ============================================================

y_true = np.array(all_ground_truth, dtype=np.int8)

y_probs = np.array(
    all_probabilities,
    dtype=np.float32
)

y_pred = (y_probs >= THRESHOLD).astype(np.int8)

# ============================================================
# THRESHOLD COMPARISON
# ============================================================

y_probs = np.array(all_probabilities, dtype=np.float32)

threshold_results = []

print("\n" + "=" * 65)
print("THRESHOLD COMPARISON")
print("=" * 65)

print(
    f"{'Threshold':<12}"
    f"{'Precision':<14}"
    f"{'Recall':<14}"
    f"{'F1':<12}"
)

for threshold in np.arange(0.1, 1.0, 0.05):

    threshold_predictions = (
        y_probs >= threshold
    ).astype(np.int8)

    precision_t, recall_t, f1_t, _ = (
        precision_recall_fscore_support(
            y_true,
            threshold_predictions,
            average="binary",
            pos_label=1,
            zero_division=0
        )
    )

    result = {
        "threshold": round(float(threshold), 2),
        "precision": float(precision_t),
        "recall": float(recall_t),
        "f1": float(f1_t)
    }

    threshold_results.append(result)

    print(
        f"{threshold:<12.2f}"
        f"{precision_t:<14.4f}"
        f"{recall_t:<14.4f}"
        f"{f1_t:<12.4f}"
    )

best_result = max(
    threshold_results,
    key=lambda result: result["f1"]
)

print("\nBest threshold by F1:")
print(best_result)

precision, recall, f1, _ = (
    precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        pos_label=1,
        zero_division=0
    )
)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = matrix.ravel()

coverage_percentage = (
    total_covered_characters / total_characters * 100
    if total_characters else 0
)


# ============================================================
# 10. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("FINAL EVALUATION RESULTS")
print("=" * 65)

print("\nDataset:")
print("Validation articles:", len(validation_ids))
print("Total chunks processed:", total_chunks)
print("Total article characters:", total_characters)
print("Evaluated characters:", total_covered_characters)
print("Tokenizer coverage:", round(coverage_percentage, 2), "%")

print("\nCharacter-level metrics:")
print("Threshold:", THRESHOLD)
print("Precision:", round(float(precision), 4))
print("Recall:", round(float(recall), 4))
print("F1 Score:", round(float(f1), 4))

print("\nConfusion Matrix:")
print("                 Predicted")
print("                 Non-Prop   Prop")
print(f"Actual Non-Prop  {tn:8d} {fp:8d}")
print(f"Actual Prop      {fn:8d} {tp:8d}")

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Non-propaganda",
            "Propaganda"
        ],
        zero_division=0,
        digits=4
    )
)


# ============================================================
# 11. SAVE RESULTS
# ============================================================

results = {
    "model": str(MODEL_DIR),
    "threshold": THRESHOLD,
    "evaluation_level": "character",
    "validation_articles": len(validation_ids),
    "total_chunks": total_chunks,
    "total_characters": total_characters,
    "evaluated_characters": total_covered_characters,
    "tokenizer_coverage_percentage": coverage_percentage,
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "confusion_matrix": {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    },
    "articles": article_results
}

results_path = OUTPUT_DIR / "evaluation_results.json"

with open(results_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("\nResults saved to:", results_path)

print("\n" + "=" * 65)
print("EVALUATION COMPLETE")
print("=" * 65)

# ============================================================
# 12. SAVE ERROR ANALYSIS
# ============================================================

error_report_path = OUTPUT_DIR / "error_analysis.json"

with open(error_report_path, "w", encoding="utf-8") as f:
    json.dump(error_examples, f, indent=4, ensure_ascii=False)

print("\nError analysis saved to:", error_report_path)
print("Total error regions:", len(error_examples))
print(
    "False positives:",
    sum(1 for e in error_examples if e["error_type"] == "false_positive")
)
print(
    "False negatives:",
    sum(1 for e in error_examples if e["error_type"] == "false_negative")
)
