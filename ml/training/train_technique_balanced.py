import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "processed" / "techniques_final"
SPLIT_FILE = BASE_DIR / "training" / "splits" / "article_split_final.json"

# Transfer learning: initialize the encoder from the final
# binary propaganda detector. The 14-class head is newly initialized.
PROPAGANDA_MODEL_DIR = (
    BASE_DIR / "models" / "deberta-propaganda-final" / "best"
)
OUTPUT_DIR = BASE_DIR / "models" / "deberta-technique-balanced"

TRAIN_FILE = PROCESSED_DIR / "train.json"
VAL_FILE = PROCESSED_DIR / "validation.json"
LABEL_MAP_FILE = PROCESSED_DIR / "label_map.json"

MAX_LENGTH = 256
TOKENIZE_BATCH_SIZE = 128

BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
EPOCHS = 5
EARLY_STOPPING_PATIENCE = 2

# Moderately oversample minority classes without fully flattening
# the original class distribution. Class loss weights are disabled
# in this experiment to avoid double correction.
SAMPLER_POWER = 0.75

LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0

USE_FP16 = True
NUM_WORKERS = 0


# ============================================================
# REPRODUCIBILITY / DEVICE
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_article_id(value) -> str:
    value = str(value)
    return value[len("article"):] if value.startswith("article") else value


set_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = USE_FP16 and DEVICE.type == "cuda"

print("=" * 68)
print("RHETORICLENS — BALANCED TECHNIQUE CLASSIFIER EXPERIMENT")
print("=" * 68)
print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "Total VRAM:",
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
        "GB",
    )
print("FP16:", USE_FP16)
print("Transfer-learning checkpoint:", PROPAGANDA_MODEL_DIR)
print("Output:", OUTPUT_DIR)


# ============================================================
# VALIDATE FILES AND SPLITS
# ============================================================

for required_path in (TRAIN_FILE, VAL_FILE, LABEL_MAP_FILE, SPLIT_FILE):
    if not required_path.exists():
        raise FileNotFoundError(f"Required file not found: {required_path}")

if not PROPAGANDA_MODEL_DIR.exists():
    raise FileNotFoundError(
        f"Binary model checkpoint not found: {PROPAGANDA_MODEL_DIR}"
    )

with SPLIT_FILE.open("r", encoding="utf-8") as f:
    split = json.load(f)

split_train_ids = {normalize_article_id(x) for x in split["train"]}
split_val_ids = {normalize_article_id(x) for x in split["validation"]}
split_test_ids = {normalize_article_id(x) for x in split["test"]}

if split_train_ids & split_val_ids or split_train_ids & split_test_ids or split_val_ids & split_test_ids:
    raise ValueError("Article split contains overlap.")

with TRAIN_FILE.open("r", encoding="utf-8") as f:
    train_examples = json.load(f)

with VAL_FILE.open("r", encoding="utf-8") as f:
    val_examples = json.load(f)

with LABEL_MAP_FILE.open("r", encoding="utf-8") as f:
    label_map = json.load(f)

# JSON keys are strings; convert label IDs to integers.
label_map = {name: int(index) for name, index in label_map.items()}
num_labels = len(label_map)

if sorted(label_map.values()) != list(range(num_labels)):
    raise ValueError("Label map IDs must be dense integers from 0 to N-1.")

id2label = {index: name for name, index in label_map.items()}
label2id = dict(label_map)

print("\nArticle split verified:")
print("Training articles:", len(split_train_ids))
print("Validation articles:", len(split_val_ids))
print("Test articles:", len(split_test_ids), "(held out; not loaded)")
print("Technique classes:", num_labels)
print("Training examples:", len(train_examples))
print("Validation examples:", len(val_examples))


def validate_examples(examples, allowed_ids, name):
    observed_ids = set()
    class_counts = Counter()

    for index, example in enumerate(examples):
        required = {"article_id", "text", "context", "technique"}
        missing = required - set(example)
        if missing:
            raise ValueError(f"{name} example {index} missing keys: {sorted(missing)}")

        article_id = normalize_article_id(example["article_id"])
        observed_ids.add(article_id)

        if article_id not in allowed_ids:
            raise ValueError(
                f"{name} contains article {article_id} outside its assigned split."
            )

        technique = example["technique"]
        if technique not in label_map:
            raise ValueError(f"Unknown technique label: {technique}")

        if not str(example["text"]).strip():
            raise ValueError(f"{name} example {index} has an empty span.")

        if not str(example["context"]).strip():
            raise ValueError(f"{name} example {index} has empty context.")

        class_counts[technique] += 1

    return observed_ids, class_counts


train_article_ids, train_counts = validate_examples(
    train_examples, split_train_ids, "Training"
)
val_article_ids, val_counts = validate_examples(
    val_examples, split_val_ids, "Validation"
)

if train_article_ids & val_article_ids:
    raise ValueError("Train/validation examples contain article overlap.")

missing_train_classes = set(label_map) - set(train_counts)
if missing_train_classes:
    raise ValueError(
        "These technique classes have no training examples: "
        + ", ".join(sorted(missing_train_classes))
    )

print("\nExample-level split checks: PASSED")
print("Annotated training articles:", len(train_article_ids))
print("Annotated validation articles:", len(val_article_ids))


# ============================================================
# TOKENIZER AND PAIR ENCODING
# ============================================================

print("\nLoading tokenizer from binary checkpoint...")
tokenizer = AutoTokenizer.from_pretrained(
    PROPAGANDA_MODEL_DIR,
    use_fast=True,
)
if not tokenizer.is_fast:
    raise RuntimeError("A fast tokenizer is required.")

def encode_examples(examples, name):
    all_input_ids = []
    all_attention_masks = []
    all_token_type_ids = []
    all_labels = []

    spans = [str(item["text"]) for item in examples]
    contexts = [str(item["context"]) for item in examples]
    labels = [label_map[item["technique"]] for item in examples]

    print(f"Tokenizing {name} examples...")

    for start in range(0, len(examples), TOKENIZE_BATCH_SIZE):
        end = min(start + TOKENIZE_BATCH_SIZE, len(examples))

        # Sequence A is the exact annotated span.
        # Sequence B is its sentence/context.
        batch = tokenizer(
            spans[start:end],
            contexts[start:end],
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_attention_mask=True,
        )

        all_input_ids.extend(batch["input_ids"])
        all_attention_masks.extend(batch["attention_mask"])

        if "token_type_ids" in batch:
            all_token_type_ids.extend(batch["token_type_ids"])

        if (end % 1000 == 0) or end == len(examples):
            print(f"  {name}: {end}/{len(examples)}")

    if len(all_input_ids) != len(labels):
        raise RuntimeError(f"{name} tokenization count mismatch.")

    return {
        "input_ids": all_input_ids,
        "attention_mask": all_attention_masks,
        "token_type_ids": all_token_type_ids if all_token_type_ids else None,
        "labels": labels,
    }


train_encoded = encode_examples(train_examples, "training")
val_encoded = encode_examples(val_examples, "validation")


# ============================================================
# MODERATE CLASS-BALANCED SAMPLING
# ============================================================

train_label_counts = np.zeros(num_labels, dtype=np.int64)
for name, index in label_map.items():
    train_label_counts[index] = train_counts[name]

if np.any(train_label_counts == 0):
    raise ValueError("At least one technique class has zero training examples.")

print("\\nTraining class distribution:")
for name, index in sorted(label_map.items(), key=lambda item: item[1]):
    print(f"  {name:<42} count={train_label_counts[index]}")

# Sample examples inversely to count^0.75. This gives minority
# techniques more representation while avoiding an extreme fully
# uniform sampler. We use ordinary CrossEntropy below (no class
# weights), so imbalance is not corrected twice.
sample_weights = [
    float(train_counts[example["technique"]] ** (-SAMPLER_POWER))
    for example in train_examples
]

train_sampler = WeightedRandomSampler(
    weights=torch.as_tensor(sample_weights, dtype=torch.double),
    num_samples=len(sample_weights),
    replacement=True,
)

print(f"\\nWeightedRandomSampler enabled (power={SAMPLER_POWER}).")
print("Loss function: unweighted CrossEntropyLoss.")


# ============================================================
# PYTORCH DATASET
# ============================================================

class TechniqueDataset(Dataset):
    def __init__(self, encoded):
        self.input_ids = encoded["input_ids"]
        self.attention_masks = encoded["attention_mask"]
        self.token_type_ids = encoded["token_type_ids"]
        self.labels = encoded["labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            "input_ids": torch.tensor(self.input_ids[index], dtype=torch.long),
            "attention_mask": torch.tensor(
                self.attention_masks[index], dtype=torch.long
            ),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
        }
        if self.token_type_ids is not None:
            item["token_type_ids"] = torch.tensor(
                self.token_type_ids[index], dtype=torch.long
            )
        return item


train_dataset = TechniqueDataset(train_encoded)
val_dataset = TechniqueDataset(val_encoded)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=train_sampler,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)


# ============================================================
# LOAD CLASSIFIER WITH TRANSFERRED DEBERTA ENCODER
# ============================================================

print("\nLoading 14-class model from fine-tuned binary checkpoint...")
model = AutoModelForSequenceClassification.from_pretrained(
    PROPAGANDA_MODEL_DIR,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
    torch_dtype=torch.float32,
)

model = model.float()
model.config.problem_type = "single_label_classification"

# Reduce activation memory on the 6 GB GPU.
if hasattr(model, "gradient_checkpointing_enable"):
    model.gradient_checkpointing_enable()

model.to(DEVICE)

print("Model loaded.")
print("Encoder initialized from the fine-tuned propaganda detector.")
print("Technique classification head initialized for", num_labels, "classes.")


# ============================================================
# OPTIMIZER / LOSS / SCHEDULER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

steps_per_epoch = math.ceil(len(train_loader) / GRADIENT_ACCUMULATION_STEPS)
total_steps = steps_per_epoch * EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps,
)

scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)


# ============================================================
# VALIDATION
# ============================================================

def move_batch(batch):
    result = {
        key: value.to(DEVICE, non_blocking=True)
        for key, value in batch.items()
    }
    return result


def evaluate():
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.inference_mode():
        for batch in val_loader:
            batch = move_batch(batch)

            model_inputs = {
                "input_ids": batch["input_ids"],
                "attention_mask": batch["attention_mask"],
            }
            if "token_type_ids" in batch:
                model_inputs["token_type_ids"] = batch["token_type_ids"]

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_FP16,
            ):
                outputs = model(**model_inputs)
                loss = criterion(outputs.logits.float(), batch["labels"])

            total_loss += loss.item()
            predictions = torch.argmax(outputs.logits, dim=-1)

            all_labels.extend(batch["labels"].cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(num_labels)),
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(num_labels)),
        average="weighted",
        zero_division=0,
    )
    precision, recall, _, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=list(range(num_labels)),
        average="macro",
        zero_division=0,
    )

    return {
        "loss": total_loss / max(1, len(val_loader)),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "accuracy": float(accuracy_score(all_labels, all_predictions)),
        "labels": all_labels,
        "predictions": all_predictions,
    }


# ============================================================
# TRAINING
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
best_macro_f1 = -1.0
epochs_without_improvement = 0
history = []

print("\nStarting training...")
print("Epochs:", EPOCHS)
print("Training batches per epoch:", len(train_loader))
print("Optimizer steps per epoch:", steps_per_epoch)
print("Effective batch size:", BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
print("Best checkpoint selected by validation macro-F1.\nModerate weighted sampling; unweighted loss.")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    print("\n" + "=" * 68)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 68)

    for batch_index, batch in enumerate(train_loader):
        batch = move_batch(batch)

        model_inputs = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
        }
        if "token_type_ids" in batch:
            model_inputs["token_type_ids"] = batch["token_type_ids"]

        group_start = (
            batch_index // GRADIENT_ACCUMULATION_STEPS
        ) * GRADIENT_ACCUMULATION_STEPS
        group_size = min(
            GRADIENT_ACCUMULATION_STEPS,
            len(train_loader) - group_start,
        )

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_FP16,
        ):
            outputs = model(**model_inputs)
            loss = criterion(outputs.logits.float(), batch["labels"])
            scaled_loss = loss / group_size

        scaler.scale(scaled_loss).backward()
        running_loss += loss.item()

        is_accumulation_step = (
            (batch_index + 1) % GRADIENT_ACCUMULATION_STEPS == 0
        )
        is_last_batch = batch_index + 1 == len(train_loader)

        if is_accumulation_step or is_last_batch:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            new_scale = scaler.get_scale()

            # If the scale decreased, GradScaler skipped the optimizer update.
            if new_scale >= old_scale:
                scheduler.step()

            optimizer.zero_grad(set_to_none=True)

        if (batch_index + 1) % 100 == 0:
            print(
                f"Batch {batch_index + 1}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    train_loss = running_loss / max(1, len(train_loader))
    metrics = evaluate()

    print("\nEpoch summary:")
    print(f"Training loss:      {train_loss:.4f}")
    print(f"Validation loss:    {metrics['loss']:.4f}")
    print(f"Macro precision:    {metrics['macro_precision']:.4f}")
    print(f"Macro recall:       {metrics['macro_recall']:.4f}")
    print(f"Validation macro-F1:{metrics['macro_f1']:.4f}")
    print(f"Validation weighted-F1: {metrics['weighted_f1']:.4f}")
    print(f"Validation accuracy:   {metrics['accuracy']:.4f}")

    epoch_record = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": metrics["loss"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "accuracy": metrics["accuracy"],
    }
    history.append(epoch_record)

    if metrics["macro_f1"] > best_macro_f1:
        best_macro_f1 = metrics["macro_f1"]
        epochs_without_improvement = 0

        best_dir = OUTPUT_DIR / "best"
        model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)

        report = classification_report(
            metrics["labels"],
            metrics["predictions"],
            labels=list(range(num_labels)),
            target_names=[id2label[i] for i in range(num_labels)],
            output_dict=True,
            zero_division=0,
        )
        matrix = confusion_matrix(
            metrics["labels"],
            metrics["predictions"],
            labels=list(range(num_labels)),
        )

        (OUTPUT_DIR / "best_validation_report.json").write_text(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "metrics": epoch_record,
                    "classification_report": report,
                    "confusion_matrix": matrix.tolist(),
                    "label_map": label_map,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        print("\nNew best technique model saved!")
        print("Best validation macro-F1:", round(best_macro_f1, 4))
    else:
        epochs_without_improvement += 1
        print(
            f"No macro-F1 improvement for "
            f"{epochs_without_improvement} epoch(s)."
        )

    (OUTPUT_DIR / "training_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
        print("\nEarly stopping: validation macro-F1 did not improve.")
        break

print("\n" + "=" * 68)
print("TECHNIQUE CLASSIFIER TRAINING COMPLETE")
print("=" * 68)
print("Best validation macro-F1:", round(best_macro_f1, 4))
print("Best model:", OUTPUT_DIR / "best")
print("Validation report:", OUTPUT_DIR / "best_validation_report.json")
print("Training history:", OUTPUT_DIR / "training_history.json")
print("\nThe held-out test dataset was NOT loaded or evaluated.")
