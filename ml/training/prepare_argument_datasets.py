"""Download and save Phase 5 Claim & Evidence Extraction datasets locally."""

import json
from collections import Counter
from pathlib import Path
from datasets import load_dataset


BASE_DIR = Path(__file__).resolve().parent.parent
AM_DIR = BASE_DIR / "datasets" / "argument_mining"
PERSPECTRUM_DIR = BASE_DIR / "datasets" / "perspectrum"


def save_argument_mining_dataset() -> None:
    """Save the Webis/PE full-document BIO argument mining dataset locally."""
    AM_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("giocantona/argument-mining-acc-windowfix-fulldoc")
    label_names = ds["train"].features["ner_tags"].feature.names

    with (AM_DIR / "label_names.json").open("w", encoding="utf-8") as f:
        json.dump(label_names, f, indent=2)

    stats = {}
    for split in ["train", "validation", "test"]:
        rows = [dict(row) for row in ds[split]]
        with (AM_DIR / f"{split}.json").open("w", encoding="utf-8") as f:
            json.dump(rows, f)
        tag_counts = Counter(tag for row in rows for tag in row["ner_tags"])
        avg_tokens = sum(len(row["tokens"]) for row in rows) / max(len(rows), 1)
        stats[split] = {
            "docs": len(rows),
            "avg_tokens": round(avg_tokens, 1),
            "tag_counts": {label_names[k]: v for k, v in sorted(tag_counts.items())},
        }
        print(f"argument_mining/{split}: {stats[split]}")

    with (AM_DIR / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def save_perspectrum_dataset() -> None:
    """Save the PERSPECTRUM claim-perspective stance dataset locally."""
    PERSPECTRUM_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("tasksource/perspectrum")

    stats = {}
    for split in ["train", "validation", "test"]:
        rows = [
            {
                "claim": row["sentence1"],
                "perspective": row["sentence2"],
                "label": row["labels"],
            }
            for row in ds[split]
        ]
        with (PERSPECTRUM_DIR / f"{split}.json").open("w", encoding="utf-8") as f:
            json.dump(rows, f)
        label_counts = dict(Counter(row["label"] for row in rows))
        stats[split] = {"pairs": len(rows), "label_counts": label_counts}
        print(f"perspectrum/{split}: {stats[split]}")

    with (PERSPECTRUM_DIR / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    save_argument_mining_dataset()
    save_perspectrum_dataset()
