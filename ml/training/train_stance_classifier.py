"""Train Model 3B: Claim-Evidence Stance Classifier (SUPPORT vs UNDERMINE) on PERSPECTRUM."""

import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


SEED = 42
MODEL_NAME = "google/electra-small-discriminator"
MAX_LENGTH = 96
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0

LABEL_MAP = {"SUPPORT": 0, "UNDERMINE": 1}
ID_TO_LABEL = {0: "SUPPORT", 1: "UNDERMINE"}

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets" / "perspectrum"
OUTPUT_DIR = BASE_DIR / "models" / "electra-stance-classifier"
BEST_DIR = OUTPUT_DIR / "best"
EVAL_DIR = BASE_DIR / "evaluation" / "stance_classification"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class StancePairDataset(Dataset):
    def __init__(self, rows: List[dict], tokenizer):
        self.claims = [r["claim"] for r in rows]
        self.perspectives = [r["perspective"] for r in rows]
        self.labels = [LABEL_MAP[r["label"]] for r in rows]
        self.enc = tokenizer(
            self.claims,
            self.perspectives,
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def evaluate(model, loader: DataLoader, device: torch.device) -> Dict:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    total_loss = 0.0
    loss_fn = nn.CrossEntropyLoss()

    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits, labels)
            total_loss += float(loss.item())

            preds = logits.argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().tolist())

    p, r, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    report = classification_report(
        all_labels,
        all_preds,
        labels=[0, 1],
        target_names=["SUPPORT", "UNDERMINE"],
        zero_division=0,
        digits=4,
    )
    return {
        "loss": round(total_loss / max(len(loader), 1), 4),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
        "report": report,
    }


def main() -> None:
    set_seed(SEED)
    torch.set_num_threads(os.cpu_count() or 8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with (DATA_DIR / "train.json").open("r", encoding="utf-8") as f:
        train_rows = json.load(f)
    with (DATA_DIR / "validation.json").open("r", encoding="utf-8") as f:
        val_rows = json.load(f)
    with (DATA_DIR / "test.json").open("r", encoding="utf-8") as f:
        test_rows = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID_TO_LABEL,
        label2id=LABEL_MAP,
    ).to(device)

    train_ds = StancePairDataset(train_rows, tokenizer)
    val_ds = StancePairDataset(val_rows, tokenizer)
    test_ds = StancePairDataset(test_rows, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    BEST_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

            if step % 50 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch}/{EPOCHS} step {step}/{len(train_loader)} "
                    f"loss={running_loss/step:.4f} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

        val_metrics = evaluate(model, val_loader, device)
        print(
            f"Epoch {epoch} Validation: loss={val_metrics['loss']} "
            f"macro_f1={val_metrics['macro_f1']} acc={val_metrics['accuracy']}",
            flush=True,
        )
        history.append({"epoch": epoch, "train_loss": round(running_loss / len(train_loader), 4), **{k: v for k, v in val_metrics.items() if k != "report"}})

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            model.save_pretrained(BEST_DIR)
            tokenizer.save_pretrained(BEST_DIR)
            print(f"  Saved new best stance model to {BEST_DIR} (val macro_f1={best_val_f1})", flush=True)

    best_model = AutoModelForSequenceClassification.from_pretrained(BEST_DIR).to(device)
    test_metrics = evaluate(best_model, test_loader, device)
    print("\n=== HELD-OUT PERSPECTRUM TEST EVALUATION ===", flush=True)
    print(test_metrics["report"], flush=True)

    summary = {
        "model_name": MODEL_NAME,
        "dataset": "tasksource/perspectrum",
        "splits": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
        "best_val_macro_f1": best_val_f1,
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "report"},
        "history": history,
    }
    with (EVAL_DIR / "test_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (EVAL_DIR / "test_report.txt").open("w", encoding="utf-8") as f:
        f.write(test_metrics["report"])
    print(f"Saved stance evaluation results to {EVAL_DIR}")


if __name__ == "__main__":
    main()
