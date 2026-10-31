import json
from collections import Counter, defaultdict
from pathlib import Path


# ============================================================
# RHETORICLENS — PREPARE SEMEVAL TECHNIQUE CLASSIFICATION DATA
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "semeval2020" / "datasets"
ARTICLES_DIR = DATASET_DIR / "train-articles"
LABELS_FILE = DATASET_DIR / "train-task2-TC.labels"
SPLIT_FILE = Path(__file__).resolve().parent / "splits" / "article_split_final.json"
OUTPUT_DIR = BASE_DIR / "processed" / "techniques_final"


def normalize_article_id(value: str) -> str:
    value = str(value).strip()
    return value.removeprefix("article")


def load_split():
    with SPLIT_FILE.open("r", encoding="utf-8") as f:
        split = json.load(f)

    normalized = {
        name: {normalize_article_id(x) for x in split[name]}
        for name in ("train", "validation", "test")
    }

    if normalized["train"] & normalized["validation"]:
        raise ValueError("Train/validation article overlap detected.")
    if normalized["train"] & normalized["test"]:
        raise ValueError("Train/test article overlap detected.")
    if normalized["validation"] & normalized["test"]:
        raise ValueError("Validation/test article overlap detected.")

    return normalized


def load_annotations():
    annotations = []
    malformed = 0

    with LABELS_FILE.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            # SemEval labels are whitespace-delimited. The technique label
            # is the content between article ID and the final two offsets.
            parts = line.split()
            if len(parts) < 4:
                malformed += 1
                print(f"Skipping malformed annotation at line {line_number}: {line!r}")
                continue

            article_id = normalize_article_id(parts[0])
            technique = " ".join(parts[1:-2]).strip()

            try:
                start, end = int(parts[-2]), int(parts[-1])
            except ValueError:
                malformed += 1
                print(f"Skipping invalid offsets at line {line_number}: {line!r}")
                continue

            if not technique or start < 0 or end <= start:
                malformed += 1
                print(f"Skipping invalid annotation at line {line_number}: {line!r}")
                continue

            annotations.append({
                "article_id": article_id,
                "technique": technique,
                "start": start,
                "end": end,
            })

    return annotations, malformed


def make_line_ranges(text):
    """Return (start, end) offsets for each source line, preserving newlines."""
    ranges = []
    cursor = 0
    for line in text.splitlines(keepends=True):
        end = cursor + len(line)
        ranges.append((cursor, end))
        cursor = end
    if not ranges or cursor < len(text):
        ranges.append((cursor, len(text)))
    return ranges


def extract_context(text, start, end, line_ranges, radius=1):
    """Get the containing sentence line(s), plus one line on each side."""
    if not line_ranges:
        return text

    first_line = None
    last_line = None
    last_char = max(start, end - 1)

    for i, (line_start, line_end) in enumerate(line_ranges):
        if first_line is None and line_start <= start < line_end:
            first_line = i
        if line_start <= last_char < line_end:
            last_line = i
            break

    if first_line is None:
        first_line = 0
    if last_line is None:
        last_line = first_line

    context_first = max(0, first_line - radius)
    context_last = min(len(line_ranges) - 1, last_line + radius)

    context_start = line_ranges[context_first][0]
    context_end = line_ranges[context_last][1]
    return text[context_start:context_end].strip()


def main():
    print("=" * 65)
    print("RHETORICLENS — TECHNIQUE DATASET PREPARATION")
    print("=" * 65)

    for path in (ARTICLES_DIR, LABELS_FILE, SPLIT_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required dataset path not found: {path}")

    split = load_split()
    all_split_ids = set.union(*split.values())
    print("Article split:")
    print(f"  Training:   {len(split['train'])}")
    print(f"  Validation: {len(split['validation'])}")
    print(f"  Test:       {len(split['test'])}")
    print("  Overlap:    None")

    annotation_rows, malformed = load_annotations()
    print(f"\nTechnique annotations loaded: {len(annotation_rows)}")
    print(f"Malformed rows skipped:      {malformed}")

    # Normalize article filenames once, so either article123.txt or 123.txt
    # naming conventions are supported.
    article_paths = {}
    for path in ARTICLES_DIR.glob("*.txt"):
        article_id = normalize_article_id(path.stem)
        if article_id in article_paths:
            raise ValueError(f"Duplicate article files found for ID {article_id}")
        article_paths[article_id] = path

    missing_files = sorted(all_split_ids - set(article_paths))
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} split article files are missing. "
            f"Examples: {missing_files[:10]}"
        )

    # Keep every annotation row. SemEval technique spans can overlap and a
    # span/article may have more than one technique label.
    records = {"train": [], "validation": [], "test": []}
    article_to_split = {}
    for split_name, ids in split.items():
        for article_id in ids:
            article_to_split[article_id] = split_name

    article_cache = {}
    line_cache = {}
    out_of_bounds = 0
    unassigned = 0

    for index, annotation in enumerate(annotation_rows, start=1):
        article_id = annotation["article_id"]
        split_name = article_to_split.get(article_id)
        if split_name is None:
            unassigned += 1
            continue

        if article_id not in article_cache:
            text = article_paths[article_id].read_text(encoding="utf-8")
            article_cache[article_id] = text
            line_cache[article_id] = make_line_ranges(text)

        text = article_cache[article_id]
        start, end = annotation["start"], annotation["end"]
        if end > len(text):
            out_of_bounds += 1
            continue

        span_text = text[start:end]
        if not span_text.strip():
            out_of_bounds += 1
            continue

        context = extract_context(
            text,
            start,
            end,
            line_cache[article_id],
            radius=1,
        )

        records[split_name].append({
            "article_id": article_id,
            "text": span_text,
            "context": context,
            "technique": annotation["technique"],
            "start": start,
            "end": end,
        })

        if index % 1000 == 0:
            print(f"Processed {index}/{len(annotation_rows)} annotation rows...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, rows in records.items():
        output_path = OUTPUT_DIR / f"{split_name}.json"
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
        print(f"Saved {split_name}: {len(rows)} examples -> {output_path}")

    # Build class IDs from training labels only. The validation/test sets do
    # not influence the training label vocabulary.
    train_classes = sorted({row["technique"] for row in records["train"]})
    label_map = {label: index for index, label in enumerate(train_classes)}
    with (OUTPUT_DIR / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)

    print("\nTechnique distribution:")
    overall_counts = Counter(row["technique"] for row in records["train"])
    for label, count in overall_counts.most_common():
        print(f"  {label:<42} {count}")

    missing_in_train = sorted({
        row["technique"]
        for split_name in ("validation", "test")
        for row in records[split_name]
        if row["technique"] not in label_map
    })
    if missing_in_train:
        print("\nWARNING: Labels present in validation/test but absent from training:")
        for label in missing_in_train:
            print(f"  - {label}")

    print("\nArticle counts represented in annotation examples:")
    for split_name, rows in records.items():
        ids = {row["article_id"] for row in rows}
        print(f"  {split_name:<12} {len(ids)} articles / {len(rows)} examples")

    print(f"\nOut-of-bounds/empty spans skipped: {out_of_bounds}")
    print(f"Annotations outside split IDs:     {unassigned}")
    print(f"Technique classes in training:      {len(label_map)}")
    print(f"Label map saved: {OUTPUT_DIR / 'label_map.json'}")
    print("\nPreparation complete. Original annotations were not modified.")


if __name__ == "__main__":
    main()
