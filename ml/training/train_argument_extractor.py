"""Train Model 3A: Claim & Evidence (Premise) BIO Span Extractor on CPU."""

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


SEED = 42
MODEL_NAME = "google/electra-small-discriminator"
MAX_LENGTH = 256
STRIDE = 32
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets" / "argument_mining"
OUTPUT_DIR = BASE_DIR / "models" / "electra-argument-extractor"
BEST_DIR = OUTPUT_DIR / "best"
EVAL_DIR = BASE_DIR / "evaluation" / "argument_extraction"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def chunk_document(
    tokens: List[str],
    ner_tags: List[int],
    tokenizer,
    max_length: int = MAX_LENGTH,
    stride: int = STRIDE,
) -> List[Dict[str, List[int]]]:
    """Tokenize a word-level document into overlapping subword chunks with aligned BIO labels."""
    enc = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        padding="max_length",
    )

    chunks = []
    for chunk_idx in range(len(enc["input_ids"])):
        word_ids = enc.word_ids(batch_index=chunk_idx)
        labels = []
        prev_word_idx = None
        for w_idx in word_ids:
            if w_idx is None:
                labels.append(-100)
            elif w_idx != prev_word_idx:
                labels.append(int(ner_tags[w_idx]))
            else:
                # Propagate I-tag to continuation subwords; B-tag becomes I-tag
                tag = int(ner_tags[w_idx])
                if tag == 1:  # B-PREMISE -> I-PREMISE
                    tag = 2
                elif tag == 3:  # B-CLAIM -> I-CLAIM
                    tag = 4
                labels.append(tag)
            prev_word_idx = w_idx

        chunks.append(
            {
                "input_ids": enc["input_ids"][chunk_idx],
                "attention_mask": enc["attention_mask"][chunk_idx],
                "labels": labels,
            }
        )
    return chunks


class ArgumentChunkDataset(Dataset):
    def __init__(self, rows: List[dict], tokenizer):
        self.samples: List[Dict[str, List[int]]] = []
        for row in rows:
            self.samples.extend(chunk_document(row["tokens"], row["ner_tags"], tokenizer))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.samples[idx]
        return {
            "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(item["labels"], dtype=torch.long),
        }


def evaluate(model, loader: DataLoader, label_names: List[str], device: torch.device) -> Dict:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    total_loss = 0.0
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            total_loss += float(loss.item())

            preds = logits.argmax(dim=-1).cpu().numpy()
            gold = labels.cpu().numpy()
            mask = gold != -100
            all_preds.extend(preds[mask].tolist())
            all_labels.extend(gold[mask].tolist())

    avg_loss = total_loss / max(len(loader), 1)
    p, r, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    report = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(label_names))),
        target_names=label_names,
        zero_division=0,
        digits=4,
    )
    return {
        "loss": round(avg_loss, 4),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "report": report,
    }


def main() -> None:
    set_seed(SEED)
    torch.set_num_threads(os.cpu_count() or 8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with (DATA_DIR / "label_names.json").open("r", encoding="utf-8") as f:
        label_names = json.load(f)

    with (DATA_DIR / "train.json").open("r", encoding="utf-8") as f:
        train_rows = json.load(f)
    with (DATA_DIR / "validation.json").open("r", encoding="utf-8") as f:
        val_rows = json.load(f)
    with (DATA_DIR / "test.json").open("r", encoding="utf-8") as f:
        test_rows = json.load(f)

    id2label = {i: name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in enumerate(label_names)}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    train_ds = ArgumentChunkDataset(train_rows, tokenizer)
    val_ds = ArgumentChunkDataset(val_rows, tokenizer)
    test_ds = ArgumentChunkDataset(test_rows, tokenizer)

    print(
        f"Chunks — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)} "
        f"| device={device}, threads={torch.get_num_threads()}"
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Slightly boost B-PREMISE and B-CLAIM boundary weights while keeping O balanced
    class_weights = torch.tensor([1.0, 2.0, 1.0, 1.8, 1.0], dtype=torch.float, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)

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
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

            if step % 30 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch}/{EPOCHS} step {step}/{len(train_loader)} "
                    f"loss={running_loss/step:.4f} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

        val_metrics = evaluate(model, val_loader, label_names, device)
        print(
            f"Epoch {epoch} Validation: loss={val_metrics['loss']} "
            f"macro_f1={val_metrics['macro_f1']} weighted_f1={val_metrics['weighted_f1']} "
            f"acc={val_metrics['accuracy']}",
            flush=True,
        )
        history.append({"epoch": epoch, "train_loss": round(running_loss / len(train_loader), 4), **{k: v for k, v in val_metrics.items() if k != "report"}})

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            model.save_pretrained(BEST_DIR)
            tokenizer.save_pretrained(BEST_DIR)
            print(f"  Saved new best checkpoint to {BEST_DIR} (val macro_f1={best_val_f1})", flush=True)

    # Held-out test evaluation
    best_model = AutoModelForTokenClassification.from_pretrained(BEST_DIR).to(device)
    test_metrics = evaluate(best_model, test_loader, label_names, device)
    print("\n=== HELD-OUT TEST EVALUATION ===", flush=True)
    print(test_metrics["report"], flush=True)

    summary = {
        "model_name": MODEL_NAME,
        "dataset": "giocantona/argument-mining-acc-windowfix-fulldoc",
        "splits": {"train_docs": len(train_rows), "val_docs": len(val_rows), "test_docs": len(test_rows)},
        "chunks": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "best_val_macro_f1": best_val_f1,
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "report"},
        "history": history,
    }
    with (EVAL_DIR / "test_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (EVAL_DIR / "test_report.txt").open("w", encoding="utf-8") as f:
        f.write(test_metrics["report"])
    print(f"Saved evaluation results to {EVAL_DIR}")


if __name__ == "__main__":
    main()
