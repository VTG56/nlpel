import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import precision_recall_fscore_support


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
MODEL_NAME = "microsoft/deberta-v3-base"

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "processed" / "final"
OUTPUT_DIR = BASE_DIR / "models" / "deberta-propaganda-final"
SPLIT_FILE = Path(__file__).resolve().parent / "splits" / "article_split_final.json"

TRAIN_FILE = PROCESSED_DIR / "train.json"
VAL_FILE = PROCESSED_DIR / "validation.json"
TEST_FILE = PROCESSED_DIR / "test.json"  # Checked for isolation; never loaded for training.

MAX_LENGTH = 384
BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
EPOCHS = 3

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
USE_FP16 = True


# ============================================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = USE_FP16 and DEVICE.type == "cuda"

print("=" * 65)
print("RHETORICLENS — FINAL PROPAGANDA DETECTOR TRAINING")
print("=" * 65)
print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("Total VRAM:", round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2), "GB")
print("FP16:", USE_FP16)
print("Output:", OUTPUT_DIR)


# ============================================================
# 3. CHECK SPLIT ISOLATION BEFORE LOADING TRAINING DATA
# ============================================================

for required_file in (TRAIN_FILE, VAL_FILE, TEST_FILE, SPLIT_FILE):
    if not required_file.exists():
        raise FileNotFoundError(f"Required file not found: {required_file}")

with SPLIT_FILE.open("r", encoding="utf-8") as f:
    split = json.load(f)

def normalize_article_id(value):
    """Normalize split IDs such as 'article12345' to '12345'."""
    article_id = str(value).strip()
    if article_id.startswith("article"):
        article_id = article_id[len("article"): ]
    return article_id

def normalized_id_set(values, split_name):
    normalized = [normalize_article_id(value) for value in values]
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"Duplicate article IDs after normalization in {split_name} split")
    return set(normalized)

train_ids = normalized_id_set(split["train"], "train")
val_ids = normalized_id_set(split["validation"], "validation")
test_ids = normalized_id_set(split["test"], "test")

if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
    raise ValueError("Article overlap detected in final split. Aborting.")

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output directory already contains files: {OUTPUT_DIR}\n"
        "To protect existing checkpoints, rename OUTPUT_DIR in this script before retraining."
    )

print("\nArticle split verified:")
print("Training articles:", len(train_ids))
print("Validation articles:", len(val_ids))
print("Test articles:", len(test_ids), "(held out; not loaded)")
print("Split ID format normalized: article123 → 123")


# ============================================================
# 4. LOAD PROCESSED DATA
# ============================================================

print("\nLoading processed datasets...")
with TRAIN_FILE.open("r", encoding="utf-8") as f:
    train_data = json.load(f)
with VAL_FILE.open("r", encoding="utf-8") as f:
    val_data = json.load(f)

print("Training chunks:", len(train_data))
print("Validation chunks:", len(val_data))


def validate_samples(samples, name, expected_article_ids):
    observed_ids = set()
    for i, sample in enumerate(samples):
        if len(sample["input_ids"]) != MAX_LENGTH:
            raise ValueError(f"{name} sample {i}: incorrect input_ids length")
        if len(sample["attention_mask"]) != MAX_LENGTH:
            raise ValueError(f"{name} sample {i}: incorrect attention_mask length")
        if len(sample["labels"]) != MAX_LENGTH:
            raise ValueError(f"{name} sample {i}: incorrect labels length")
        if not all(label in (-100, 0, 1) for label in sample["labels"]):
            raise ValueError(f"{name} sample {i}: unexpected label value")
        observed_ids.add(str(sample["article_id"]))

    if not observed_ids.issubset(expected_article_ids):
        unexpected = sorted(observed_ids - expected_article_ids)[:10]
        raise ValueError(f"{name} contains article IDs outside its split: {unexpected}")
    if name == "Training" and observed_ids & (val_ids | test_ids):
        raise ValueError("Training data contains validation/test articles")
    if name == "Validation" and observed_ids & (train_ids | test_ids):
        raise ValueError("Validation data contains training/test articles")
    print(f"{name} dataset validation: PASSED ({len(observed_ids)} articles)")


validate_samples(train_data, "Training", train_ids)
validate_samples(val_data, "Validation", val_ids)


# ============================================================
# 5. TOKEN-LEVEL CLASS WEIGHTS (SAME METHOD AS PRIOR BASELINE)
# ============================================================

label_counts = np.zeros(2, dtype=np.int64)
for sample in train_data:
    for label in sample["labels"]:
        if label in (0, 1):
            label_counts[label] += 1

if np.any(label_counts == 0):
    raise ValueError("One of the classes has no training examples.")

total = label_counts.sum()
class_weights = np.sqrt(total / (2.0 * label_counts))
class_weights = class_weights / class_weights.mean()

print("\nTraining label distribution:")
print("Non-propaganda:", int(label_counts[0]))
print("Propaganda:", int(label_counts[1]))
print("Class weights:", class_weights.tolist())


# ============================================================
# 6. PYTORCH DATASET AND LOADERS
# ============================================================

class PropagandaDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        return {
            "input_ids": torch.tensor(sample["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(sample["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(sample["labels"], dtype=torch.long),
        }


train_dataset = PropagandaDataset(train_data)
val_dataset = PropagandaDataset(val_data)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
    generator=generator,
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
)


# ============================================================
# 7. LOAD TOKENIZER AND MODEL
# ============================================================

print("\nLoading DeBERTa-v3-base...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
if not tokenizer.is_fast:
    raise RuntimeError("A fast tokenizer is required.")

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "NON_PROPAGANDA", 1: "PROPAGANDA"},
    label2id={"NON_PROPAGANDA": 0, "PROPAGANDA": 1},
    torch_dtype=torch.float32,
)
model = model.float()
model.gradient_checkpointing_enable()
model.to(DEVICE)
print("Model parameter dtype:", next(model.parameters()).dtype)
print("Model loaded successfully.")


# ============================================================
# 8. OPTIMIZER, SCHEDULER, AND LOSS
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)
steps_per_epoch = math.ceil(len(train_loader) / GRADIENT_ACCUMULATION_STEPS)
total_training_steps = steps_per_epoch * EPOCHS
warmup_steps = int(total_training_steps * WARMUP_RATIO)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_training_steps,
)

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(class_weights, dtype=torch.float32, device=DEVICE),
    ignore_index=-100,
)
scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)


def autocast_context():
    return torch.autocast(
        device_type=DEVICE.type,
        dtype=torch.float16,
        enabled=USE_FP16,
    )


# ============================================================
# 9. VALIDATION — CHUNK-LEVEL TOKEN METRICS FOR CHECKPOINTING
# ============================================================

def evaluate():
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.inference_mode():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
            attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
            labels = batch["labels"].to(DEVICE, non_blocking=True)

            with autocast_context():
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits.reshape(-1, 2).float(), labels.reshape(-1))

            total_loss += float(loss.item())
            predictions = torch.argmax(logits, dim=-1)
            valid_mask = labels != -100
            all_predictions.extend(predictions[valid_mask].cpu().tolist())
            all_labels.extend(labels[valid_mask].cpu().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="binary",
        pos_label=1,
        zero_division=0,
    )

    return {
        "loss": total_loss / max(1, len(val_loader)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


# ============================================================
# 10. TRAINING LOOP
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
best_f1 = -1.0

print("\nStarting training...")
print("Epochs:", EPOCHS)
print("Batches per epoch:", len(train_loader))
print("Optimizer steps per epoch:", steps_per_epoch)
print("Effective batch size:", BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)

try:
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        print(f"\n{'=' * 65}\nEPOCH {epoch + 1}/{EPOCHS}\n{'=' * 65}")

        for batch_index, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
            attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
            labels = batch["labels"].to(DEVICE, non_blocking=True)

            group_start = (batch_index // GRADIENT_ACCUMULATION_STEPS) * GRADIENT_ACCUMULATION_STEPS
            group_size = min(
                GRADIENT_ACCUMULATION_STEPS,
                len(train_loader) - group_start,
            )

            with autocast_context():
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits.reshape(-1, 2).float(), labels.reshape(-1))
                scaled_loss = loss / group_size

            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.item())

            is_accumulation_step = (batch_index + 1) % GRADIENT_ACCUMULATION_STEPS == 0
            is_last_batch = batch_index + 1 == len(train_loader)

            if is_accumulation_step or is_last_batch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                # If GradScaler reduced its scale, it skipped the optimizer update.
                optimizer_step_succeeded = (not USE_FP16) or scaler.get_scale() >= old_scale
                if optimizer_step_succeeded:
                    scheduler.step()

                optimizer.zero_grad(set_to_none=True)

            if (batch_index + 1) % 50 == 0:
                print(f"Batch {batch_index + 1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        train_loss = running_loss / max(1, len(train_loader))
        print("\nTraining loss:", round(train_loss, 4))
        print("Running validation...")
        metrics = evaluate()

        print("\nValidation results:")
        print("Validation loss:", round(metrics["loss"], 4))
        print("Precision:", round(metrics["precision"], 4))
        print("Recall:", round(metrics["recall"], 4))
        print("F1:", round(metrics["f1"], 4))

        epoch_dir = OUTPUT_DIR / f"epoch-{epoch + 1}"
        model.save_pretrained(epoch_dir)
        tokenizer.save_pretrained(epoch_dir)

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_dir = OUTPUT_DIR / "best"
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            print("\nNew best model saved! F1:", round(best_f1, 4))

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

except KeyboardInterrupt:
    print("\nTraining interrupted by user.")
finally:
    print("\nTraining session finished.")
    print("Model output directory:", OUTPUT_DIR)

print("\nBest validation F1:", round(best_f1, 4))
print("Best model location:", OUTPUT_DIR / "best")
