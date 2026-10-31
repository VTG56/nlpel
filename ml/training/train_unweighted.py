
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
PROCESSED_DIR = BASE_DIR / "processed"
OUTPUT_DIR = BASE_DIR / "models" / "deberta-propaganda-unweighted"

TRAIN_FILE = PROCESSED_DIR / "train.json"
VAL_FILE = PROCESSED_DIR / "validation.json"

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

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_FP16 = USE_FP16 and DEVICE.type == "cuda"

print("=" * 65)
print("RHETORICLENS — PROPAGANDA DETECTION (UNWEIGHTED EXPERIMENT)")
print("=" * 65)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "Total VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            2
        ),
        "GB"
    )

print("FP16:", USE_FP16)


# ============================================================
# 3. LOAD DATA
# ============================================================

print("\nLoading processed datasets...")

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    train_data = json.load(f)

with open(VAL_FILE, "r", encoding="utf-8") as f:
    val_data = json.load(f)

print("Training chunks:", len(train_data))
print("Validation chunks:", len(val_data))


# ============================================================
# 4. VALIDATE DATA
# ============================================================

def validate_samples(samples, name):
    for i, sample in enumerate(samples):

        assert len(sample["input_ids"]) == MAX_LENGTH
        assert len(sample["attention_mask"]) == MAX_LENGTH
        assert len(sample["labels"]) == MAX_LENGTH

        assert all(
            label in (-100, 0, 1)
            for label in sample["labels"]
        )

    print(f"{name} dataset validation: PASSED")


validate_samples(train_data, "Training")
validate_samples(val_data, "Validation")


# ============================================================
# 5. TOKEN-LEVEL LABEL DISTRIBUTION
# ============================================================

label_counts = np.zeros(2, dtype=np.int64)

for sample in train_data:
    for label in sample["labels"]:
        if label in (0, 1):
            label_counts[label] += 1

if np.any(label_counts == 0):
    raise ValueError("One of the classes has no training examples.")

print("\nTraining label distribution:")
print("Non-propaganda:", label_counts[0])
print("Propaganda:", label_counts[1])
print(
    "Propaganda token percentage:",
    round(label_counts[1] / label_counts.sum() * 100, 2),
    "%"
)
print("Loss weighting: NONE (both classes have equal weight)")


# ============================================================
# 6. PYTORCH DATASET
# ============================================================

class PropagandaDataset(Dataset):

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        return {
            "input_ids": torch.tensor(
                sample["input_ids"],
                dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                sample["attention_mask"],
                dtype=torch.long
            ),
            "labels": torch.tensor(
                sample["labels"],
                dtype=torch.long
            )
        }


train_dataset = PropagandaDataset(train_data)
val_dataset = PropagandaDataset(val_data)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# ============================================================
# 7. LOAD TOKENIZER AND MODEL
# ============================================================

print("\nLoading DeBERTa-v3-base...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "NON_PROPAGANDA",
        1: "PROPAGANDA"
    },
    label2id={
        "NON_PROPAGANDA": 0,
        "PROPAGANDA": 1
    },
    torch_dtype=torch.float32
)

# Explicitly keep model parameters in FP32.
model = model.float()

# Save memory during training.
model.gradient_checkpointing_enable()

model.to(DEVICE)

print("Model parameter dtype:", next(model.parameters()).dtype)

print("Model loaded successfully.")


# ============================================================
# 8. OPTIMIZER AND SCHEDULER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

steps_per_epoch = math.ceil(
    len(train_loader) / GRADIENT_ACCUMULATION_STEPS
)

total_training_steps = steps_per_epoch * EPOCHS

warmup_steps = int(
    total_training_steps * WARMUP_RATIO
)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_training_steps
)

# Controlled experiment: no class weighting.
# Every valid token contributes equally to the loss.
criterion = nn.CrossEntropyLoss(
    ignore_index=-100
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_FP16
)


# ============================================================
# 9. EVALUATION
# ============================================================

def evaluate():

    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_FP16
            ):

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                logits = outputs.logits

                loss = criterion(
                    logits.reshape(-1, 2).float(),
                    labels.reshape(-1)
                )

            total_loss += loss.item()

            predictions = torch.argmax(
                logits,
                dim=-1
            )

            valid_mask = labels != -100

            all_predictions.extend(
                predictions[valid_mask].cpu().tolist()
            )

            all_labels.extend(
                labels[valid_mask].cpu().tolist()
            )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="binary",
            pos_label=1,
            zero_division=0
        )
    )

    average_loss = total_loss / len(val_loader)

    return {
        "loss": average_loss,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# 10. TRAINING LOOP
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

best_f1 = -1.0

print("\nStarting training...")
print("Total epochs:", EPOCHS)
print("Batches per epoch:", len(train_loader))
print("Optimizer steps per epoch:", steps_per_epoch)

try:

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        optimizer.zero_grad(set_to_none=True)

        print(f"\n{'=' * 65}")
        print(f"EPOCH {epoch + 1}/{EPOCHS}")
        print("=" * 65)

        for batch_index, batch in enumerate(train_loader):

            input_ids = batch["input_ids"].to(
                DEVICE,
                non_blocking=True
            )

            attention_mask = batch["attention_mask"].to(
                DEVICE,
                non_blocking=True
            )

            labels = batch["labels"].to(
                DEVICE,
                non_blocking=True
            )

            # Handle the final incomplete accumulation group.
            group_start = (
                batch_index // GRADIENT_ACCUMULATION_STEPS
            ) * GRADIENT_ACCUMULATION_STEPS

            group_size = min(
                GRADIENT_ACCUMULATION_STEPS,
                len(train_loader) - group_start
            )

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_FP16
            ):

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                logits = outputs.logits

                loss = criterion(
                    logits.reshape(-1, 2).float(),
                    labels.reshape(-1)
                )

                scaled_loss = loss / group_size

            scaler.scale(scaled_loss).backward()

            running_loss += loss.item()

            is_accumulation_step = (
                (batch_index + 1) % GRADIENT_ACCUMULATION_STEPS == 0
            )

            is_last_batch = (
                batch_index + 1 == len(train_loader)
            )

            if is_accumulation_step or is_last_batch:

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    MAX_GRAD_NORM
                )

                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                new_scale = scaler.get_scale()

                # GradScaler skips the optimizer update if FP16 gradients
                # contain inf/NaN. Advance the scheduler only after a real
                # optimizer update (prevents the scheduler-order warning).
                optimizer_step_skipped = (
                    USE_FP16 and new_scale < old_scale
                )
                if not optimizer_step_skipped:
                    scheduler.step()

                optimizer.zero_grad(set_to_none=True)

            if (batch_index + 1) % 50 == 0:

                print(
                    f"Batch {batch_index + 1}/{len(train_loader)}"
                    f" | Loss: {loss.item():.4f}"
                )

        average_train_loss = (
            running_loss / len(train_loader)
        )

        print("\nTraining loss:", round(average_train_loss, 4))
        print("Running validation...")

        metrics = evaluate()

        print("\nValidation results:")
        print("Validation loss:", round(metrics["loss"], 4))
        print("Precision:", round(metrics["precision"], 4))
        print("Recall:", round(metrics["recall"], 4))
        print("F1:", round(metrics["f1"], 4))

        # Save model after each epoch.
        epoch_dir = OUTPUT_DIR / f"epoch-{epoch + 1}"

        model.save_pretrained(epoch_dir)
        tokenizer.save_pretrained(epoch_dir)

        # Save best model based on validation F1.
        if metrics["f1"] > best_f1:

            best_f1 = metrics["f1"]

            best_dir = OUTPUT_DIR / "best"

            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

            print("\nNew best model saved!")
            print("Best validation F1:", round(best_f1, 4))

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

except KeyboardInterrupt:

    print("\nTraining interrupted by user.")

finally:

    print("\nTraining session finished.")
    print("Model output directory:", OUTPUT_DIR)

print("\nBest validation F1:", round(best_f1, 4))
print("Best model location:", OUTPUT_DIR / "best")
