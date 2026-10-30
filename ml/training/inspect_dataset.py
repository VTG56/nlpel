from pathlib import Path
from collections import Counter

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "semeval2020" / "datasets"

def inspect_split(split):
    print(f"\n{'='*45}")
    print(f"{split.upper()} DATASET")
    print(f"{'='*45}")

    articles_dir = DATASET / f"{split}-articles"

    articles = {
        p.stem.replace("article", ""): p.read_text(encoding="utf-8")
        for p in articles_dir.glob("*.txt")
    }

    print("Articles:", len(articles))

    for task, filename in [
        ("SI", f"{split}-task1-SI.labels"),
        ("TC", f"{split}-task2-TC.labels")
    ]:
        path = DATASET / filename
        annotations = 0
        missing_ids = set()
        invalid_offsets = 0
        labels = Counter()

        with path.open(encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue

                article_id = parts[0]

                if article_id not in articles:
                    missing_ids.add(article_id)
                    continue

                if task == "SI":
                    _, start, end = parts
                else:
                    _, label, start, end = parts
                    labels[label] += 1

                start, end = int(start), int(end)
                annotations += 1

                if not (0 <= start < end <= len(articles[article_id])):
                    invalid_offsets += 1

        print(f"\n{task} annotations:", annotations)
        print("Missing article IDs:", len(missing_ids))
        print("Invalid offsets:", invalid_offsets)

        if task == "TC":
            print("Technique distribution:")
            for label, count in labels.most_common():
                print(f"  {label}: {count}")


for split in ["train", "dev"]:
    inspect_split(split)