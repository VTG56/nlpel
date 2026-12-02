"""Download and prepare Phase 6 Logical Fallacy datasets from official splits.

Sources:
1. LOGIC (Jin et al., 2022) — https://github.com/causalNLP/logical-fallacy
   Official splits: edu_{train,dev,test}.csv + climate_{train,dev,test}.csv
   Verified mapping via data/mappings.csv:
     - "ad hominem" -> "Ad Hominem"
     - "false dilemma" -> "False Dilemma"
     - "fallacy of extension" -> "Straw Man" (mappings.csv: Strawman-Fallacy)
   Note: LOGIC contains only fallacious examples (no ordinary/non-fallacious class).

2. CoCoLoFa (EMNLP 2024) — https://github.com/Crowd-AI-Lab/cocolofa
   Official splits: train.json, dev.json, test.json
   Supported labels in our target scope:
     - "none" -> "No Fallacy" (ordinary non-fallacious news comments)
     - "false dilemma" -> "False Dilemma"
   Note: CoCoLoFa does not contain "ad hominem" or "straw man".
"""

import csv
import io
import json
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "datasets" / "fallacy"

LOGIC_BASE = "https://raw.githubusercontent.com/causalNLP/logical-fallacy/main/data"
COCOLOFA_BASE = "https://raw.githubusercontent.com/Crowd-AI-Lab/cocolofa/main"

LOGIC_TARGET_MAP = {
    "ad hominem": "Ad Hominem",
    "false dilemma": "False Dilemma",
    "fallacy of extension": "Straw Man",
}

COCOLOFA_TARGET_MAP = {
    "none": "No Fallacy",
    "false dilemma": "False Dilemma",
}


def _fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read().decode("utf-8")


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save official LOGIC mappings.csv for provenance
    mappings_raw = _fetch_text(f"{LOGIC_BASE}/mappings.csv")
    with (OUT_DIR / "logic_mappings.csv").open("w", encoding="utf-8", newline="") as f:
        f.write(mappings_raw)

    splits_rows: Dict[str, List[dict]] = {"train": [], "dev": [], "test": []}
    other_fallacy_rows: Dict[str, List[dict]] = {"train": [], "dev": [], "test": []}
    seen_per_split: Dict[str, Set[str]] = {"train": set(), "dev": set(), "test": set()}

    # 1. Load LOGIC official edu + climate splits
    for split in ["train", "dev", "test"]:
        for subset in ["edu", "climate"]:
            raw_csv = _fetch_text(f"{LOGIC_BASE}/{subset}_{split}.csv")
            reader = csv.DictReader(io.StringIO(raw_csv))
            label_col = "updated_label" if subset == "edu" else "logical_fallacies"
            for row in reader:
                text = _normalize_text(row.get("source_article", ""))
                raw_label = row.get(label_col, "").strip().lower()
                if not text or not raw_label:
                    continue

                if raw_label in LOGIC_TARGET_MAP:
                    key = f"{LOGIC_TARGET_MAP[raw_label]}::{text.lower()}"
                    if key in seen_per_split[split]:
                        continue
                    seen_per_split[split].add(key)
                    splits_rows[split].append(
                        {
                            "text": text,
                            "label": LOGIC_TARGET_MAP[raw_label],
                            "raw_label": raw_label,
                            "source": f"logic_{subset}",
                            "split": split,
                        }
                    )
                else:
                    other_fallacy_rows[split].append(
                        {
                            "text": text,
                            "raw_label": raw_label,
                            "source": f"logic_{subset}",
                            "split": split,
                        }
                    )

    # 2. Load CoCoLoFa official train/dev/test splits
    for split in ["train", "dev", "test"]:
        articles = json.loads(_fetch_text(f"{COCOLOFA_BASE}/{split}.json"))
        for art in articles:
            for cm in art.get("comments", []):
                text = _normalize_text(cm.get("comment", ""))
                raw_label = str(cm.get("fallacy", "")).strip().lower()
                if not text or not raw_label:
                    continue

                if raw_label in COCOLOFA_TARGET_MAP:
                    mapped = COCOLOFA_TARGET_MAP[raw_label]
                    key = f"{mapped}::{text.lower()}"
                    if key in seen_per_split[split]:
                        continue
                    seen_per_split[split].add(key)
                    splits_rows[split].append(
                        {
                            "text": text,
                            "label": mapped,
                            "raw_label": raw_label,
                            "source": "cocolofa",
                            "split": split,
                        }
                    )
                else:
                    other_fallacy_rows[split].append(
                        {
                            "text": text,
                            "raw_label": raw_label,
                            "source": "cocolofa",
                            "split": split,
                        }
                    )

    # Remove any train/dev samples whose normalized text also appears in test to prevent leakage
    test_texts = {r["text"].lower() for r in splits_rows["test"]}
    for split in ["train", "dev"]:
        splits_rows[split] = [
            r for r in splits_rows[split] if r["text"].lower() not in test_texts
        ]

    stats = {}
    for split in ["train", "dev", "test"]:
        with (OUT_DIR / f"{split}.json").open("w", encoding="utf-8") as f:
            json.dump(splits_rows[split], f, indent=2)
        with (OUT_DIR / f"{split}_other_fallacies.json").open("w", encoding="utf-8") as f:
            json.dump(other_fallacy_rows[split], f, indent=2)

        by_label = dict(Counter(r["label"] for r in splits_rows[split]))
        by_source = dict(Counter(r["source"] for r in splits_rows[split]))
        stats[split] = {
            "total": len(splits_rows[split]),
            "by_label": by_label,
            "by_source": by_source,
            "other_fallacies_count": len(other_fallacy_rows[split]),
        }
        print(f"fallacy/{split}: {stats[split]}")

    metadata = {
        "label_mapping": {
            "logic": LOGIC_TARGET_MAP,
            "cocolofa": COCOLOFA_TARGET_MAP,
            "unsupported_in_cocolofa": ["ad hominem", "straw man"],
            "unsupported_in_logic": ["no fallacy / ordinary non-fallacious"],
        },
        "splits": stats,
    }
    with (OUT_DIR / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    main()
