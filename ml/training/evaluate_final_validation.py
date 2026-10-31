import json
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent  # ML/
DATASET_DIR = BASE_DIR / "datasets" / "semeval2020" / "datasets"
ARTICLES_DIR = DATASET_DIR / "train-articles"
SI_LABELS_FILE = DATASET_DIR / "train-task1-SI.labels"
SPLIT_FILE = BASE_DIR / "training" / "splits" / "article_split_final.json"
MODEL_DIR = BASE_DIR / "models" / "deberta-propaganda-final" / "best"
OUTPUT_DIR = BASE_DIR / "evaluation" / "final_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_LENGTH = 384
STRIDE = 64
BATCH_SIZE = 2
THRESHOLDS = [round(x, 2) for x in np.arange(0.10, 0.951, 0.05)]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = DEVICE.type == "cuda"


def normalize_id(value):
    value = str(value)
    return value.replace("article", "", 1) if value.startswith("article") else value


def load_spans():
    spans_by_article = {}
    with SI_LABELS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            article_id, start, end = parts
            spans_by_article.setdefault(normalize_id(article_id), []).append(
                (int(start), int(end))
            )
    return spans_by_article


def create_ground_truth(text, spans):
    labels = np.zeros(len(text), dtype=np.uint8)
    for start, end in spans:
        start = max(0, min(len(text), start))
        end = max(0, min(len(text), end))
        if start < end:
            labels[start:end] = 1
    return labels


def predict_article(text, tokenizer, model):
    encoded = tokenizer(
        text,
        max_length=MAX_LENGTH,
        truncation=True,
        stride=STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    input_ids = encoded["input_ids"]
    attention_masks = encoded["attention_mask"]
    offsets = encoded["offset_mapping"]
    num_chunks = len(input_ids)

    probability_sum = np.zeros(len(text), dtype=np.float64)
    coverage_count = np.zeros(len(text), dtype=np.uint16)

    for batch_start in range(0, num_chunks, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, num_chunks)
        batch_ids = torch.tensor(
            input_ids[batch_start:batch_end], dtype=torch.long, device=DEVICE
        )
        batch_masks = torch.tensor(
            attention_masks[batch_start:batch_end], dtype=torch.long, device=DEVICE
        )

        with torch.inference_mode():
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if USE_FP16 else nullcontext()
            )
            with autocast_context:
                logits = model(
                    input_ids=batch_ids,
                    attention_mask=batch_masks,
                ).logits
                token_probs = torch.softmax(logits.float(), dim=-1)[:, :, 1]

        token_probs = token_probs.cpu().numpy()

        for local_idx, chunk_idx in enumerate(range(batch_start, batch_end)):
            for token_idx, (start, end) in enumerate(offsets[chunk_idx]):
                if start == end:
                    continue  # special token / padding
                start = max(0, start)
                end = min(len(text), end)
                if start >= end:
                    continue
                prob = float(token_probs[local_idx, token_idx])
                probability_sum[start:end] += prob
                coverage_count[start:end] += 1

    covered = (coverage_count > 0) & np.fromiter(
        (not ch.isspace() for ch in text), dtype=bool, count=len(text)
    )
    char_probs = np.zeros(len(text), dtype=np.float32)
    char_probs[covered] = (
        probability_sum[covered] / coverage_count[covered]
    ).astype(np.float32)
    return char_probs, covered, num_chunks


def metrics_at_threshold(y_true, probabilities, threshold):
    y_pred = (probabilities >= threshold).astype(np.uint8)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    return float(precision), float(recall), float(f1), y_pred


def collect_error_regions(article_records, threshold):
    errors = []
    for record in article_records:
        text = record["text"]
        gt = record["ground_truth"]
        probs = record["probabilities"]
        covered = record["covered"]
        pred = probs >= threshold

        for error_type, mask in (
            ("false_positive", pred & (gt == 0) & covered),
            ("false_negative", (~pred) & (gt == 1) & covered),
        ):
            indices = np.flatnonzero(mask)
            if len(indices) == 0:
                continue
            groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
            for group in groups:
                start, end = int(group[0]), int(group[-1]) + 1
                if end - start < 5:
                    continue
                errors.append({
                    "article_id": record["article_id"],
                    "error_type": error_type,
                    "start": start,
                    "end": end,
                    "incorrect_text": text[start:end],
                    "mean_propaganda_probability": float(probs[start:end].mean()),
                    "context": text[max(0, start - 100):min(len(text), end + 100)],
                })
    return errors


def main():
    print("=" * 65)
    print("RHETORICLENS — FINAL MODEL / VALIDATION EVALUATION")
    print("=" * 65)
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("FP16:", USE_FP16)
    print("Model:", MODEL_DIR)

    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_DIR}")

    with SPLIT_FILE.open("r", encoding="utf-8") as f:
        split = json.load(f)

    train_ids = {normalize_id(x) for x in split["train"]}
    validation_ids = sorted({normalize_id(x) for x in split["validation"]})
    test_ids = {normalize_id(x) for x in split["test"]}
    if train_ids & set(validation_ids) or train_ids & test_ids or set(validation_ids) & test_ids:
        raise ValueError("Article overlap found in the final split.")

    print("\nValidation articles:", len(validation_ids))
    print("Test articles held out:", len(test_ids), "(not evaluated)")

    spans_by_article = load_spans()
    print("Articles with SI annotations:", len(spans_by_article))

    print("\nLoading final best checkpoint...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required for character offsets.")
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
    model.to(DEVICE)
    model.eval()
    if model.config.num_labels != 2:
        raise ValueError(f"Expected 2 labels, found {model.config.num_labels}")
    print("Model loaded successfully.")

    records = []
    all_gt = []
    all_probs = []
    total_chunks = 0
    total_chars = 0
    total_covered = 0

    print("\nEvaluating validation articles...")
    for i, article_id in enumerate(validation_ids, start=1):
        article_path = ARTICLES_DIR / f"article{article_id}.txt"
        if not article_path.exists():
            raise FileNotFoundError(f"Missing validation article: {article_path}")
        text = article_path.read_text(encoding="utf-8")
        gt = create_ground_truth(text, spans_by_article.get(article_id, []))
        probs, covered, chunks = predict_article(text, tokenizer, model)

        records.append({
            "article_id": article_id,
            "text": text,
            "ground_truth": gt,
            "probabilities": probs,
            "covered": covered,
        })
        all_gt.append(gt[covered])
        all_probs.append(probs[covered])
        total_chunks += chunks
        total_chars += len(text)
        total_covered += int(covered.sum())

        if i % 10 == 0 or i == len(validation_ids):
            print(f"Processed {i}/{len(validation_ids)} validation articles")

    y_true = np.concatenate(all_gt)
    probabilities = np.concatenate(all_probs)

    sweep = []
    for threshold in THRESHOLDS:
        p, r, f1, _ = metrics_at_threshold(y_true, probabilities, threshold)
        sweep.append({"threshold": threshold, "precision": p, "recall": r, "f1": f1})

    best = max(sweep, key=lambda x: (x["f1"], x["precision"]))
    best_threshold = best["threshold"]
    precision, recall, f1, predictions = metrics_at_threshold(
        y_true, probabilities, best_threshold
    )
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    print("\n" + "=" * 65)
    print("VALIDATION THRESHOLD SWEEP (CHARACTER LEVEL)")
    print("=" * 65)
    print(f"{'Threshold':<12}{'Precision':<14}{'Recall':<14}{'F1':<12}")
    for row in sweep:
        print(f"{row['threshold']:<12.2f}{row['precision']:<14.4f}{row['recall']:<14.4f}{row['f1']:<12.4f}")

    print("\nBest validation threshold:", best_threshold)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
    print("Confusion matrix [TN, FP, FN, TP]:", [int(tn), int(fp), int(fn), int(tp)])
    print("Validation characters evaluated:", len(y_true))
    print("Total chunks:", total_chunks)
    print("Tokenizer coverage:", round(100 * total_covered / total_chars, 2), "%")

    error_regions = collect_error_regions(records, best_threshold)
    fp_regions = sum(x["error_type"] == "false_positive" for x in error_regions)
    fn_regions = sum(x["error_type"] == "false_negative" for x in error_regions)

    results = {
        "model": str(MODEL_DIR),
        "split_file": str(SPLIT_FILE),
        "evaluation_level": "character",
        "threshold_selected_on": "validation",
        "best_validation_threshold": best_threshold,
        "validation_articles": len(validation_ids),
        "test_articles_held_out": len(test_ids),
        "total_chunks": total_chunks,
        "total_characters": total_chars,
        "evaluated_characters": int(len(y_true)),
        "tokenizer_coverage_percentage": float(100 * total_covered / total_chars),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "threshold_sweep": sweep,
        "error_region_counts": {
            "total": len(error_regions),
            "false_positive": fp_regions,
            "false_negative": fn_regions,
        },
    }

    (OUTPUT_DIR / "validation_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "validation_error_analysis.json").write_text(
        json.dumps(error_regions, indent=2), encoding="utf-8"
    )

    print("\nError regions:", len(error_regions))
    print("False-positive regions:", fp_regions)
    print("False-negative regions:", fn_regions)
    print("Results saved:", OUTPUT_DIR / "validation_results.json")
    print("Error analysis saved:", OUTPUT_DIR / "validation_error_analysis.json")
    print("\nTEST SET WAS NOT EVALUATED OR LOADED.")


if __name__ == "__main__":
    main()
