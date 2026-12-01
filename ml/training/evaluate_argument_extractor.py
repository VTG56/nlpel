"""Evaluate the saved Model 3A checkpoint on the held-out argument mining test split."""

import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer

from train_argument_extractor import ArgumentChunkDataset, BEST_DIR, DATA_DIR, EVAL_DIR, evaluate


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with (DATA_DIR / "label_names.json").open("r", encoding="utf-8") as f:
        label_names = json.load(f)
    with (DATA_DIR / "validation.json").open("r", encoding="utf-8") as f:
        val_rows = json.load(f)
    with (DATA_DIR / "test.json").open("r", encoding="utf-8") as f:
        test_rows = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(str(BEST_DIR))
    model = AutoModelForTokenClassification.from_pretrained(str(BEST_DIR)).to(device)

    val_ds = ArgumentChunkDataset(val_rows, tokenizer)
    test_ds = ArgumentChunkDataset(test_rows, tokenizer)

    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    val_metrics = evaluate(model, val_loader, label_names, device)
    test_metrics = evaluate(model, test_loader, label_names, device)

    print("=== VALIDATION EVALUATION ===")
    print(val_metrics["report"])
    print("=== HELD-OUT TEST EVALUATION ===")
    print(test_metrics["report"])

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_path": str(BEST_DIR),
        "dataset": "giocantona/argument-mining-acc-windowfix-fulldoc",
        "splits": {"val_docs": len(val_rows), "test_docs": len(test_rows)},
        "chunks": {"val": len(val_ds), "test": len(test_ds)},
        "validation_metrics": {k: v for k, v in val_metrics.items() if k != "report"},
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "report"},
    }
    with (EVAL_DIR / "test_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (EVAL_DIR / "test_report.txt").open("w", encoding="utf-8") as f:
        f.write(test_metrics["report"])
    print(f"Saved evaluation results to {EVAL_DIR}")


if __name__ == "__main__":
    main()
