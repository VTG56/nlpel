"""Evaluate the saved Model 3B checkpoint on validation and held-out PERSPECTRUM test splits."""

import json
import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_stance_classifier import BEST_DIR, DATA_DIR, EVAL_DIR, StancePairDataset, evaluate


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with (DATA_DIR / "validation.json").open("r", encoding="utf-8") as f:
        val_rows = json.load(f)
    with (DATA_DIR / "test.json").open("r", encoding="utf-8") as f:
        test_rows = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(str(BEST_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(BEST_DIR)).to(device)

    val_ds = StancePairDataset(val_rows, tokenizer)
    test_ds = StancePairDataset(test_rows, tokenizer)

    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    val_metrics = evaluate(model, val_loader, device)
    test_metrics = evaluate(model, test_loader, device)

    print("=== STANCE VALIDATION EVALUATION ===")
    print(val_metrics["report"])
    print("=== HELD-OUT PERSPECTRUM TEST EVALUATION ===")
    print(test_metrics["report"])

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_path": str(BEST_DIR),
        "dataset": "tasksource/perspectrum",
        "splits": {"validation": len(val_rows), "test": len(test_rows)},
        "validation_metrics": {k: v for k, v in val_metrics.items() if k != "report"},
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "report"},
    }
    with (EVAL_DIR / "test_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (EVAL_DIR / "test_report.txt").open("w", encoding="utf-8") as f:
        f.write(test_metrics["report"])
    print(f"Saved stance evaluation results to {EVAL_DIR}")


if __name__ == "__main__":
    main()
