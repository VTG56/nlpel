
from pathlib import Path

article_id = "786527921"

data_dir = Path("ml/datasets/semeval2020/datasets")
articles_dir = data_dir / "train-articles"
labels_file = data_dir / "train-task1-SI.labels"

# Find the original article
matches = list(articles_dir.glob(f"*{article_id}*"))

if not matches:
    raise FileNotFoundError(f"Article {article_id} not found")

article = matches[0].read_text(encoding="utf-8")

# Print the original gold propaganda spans
found = 0

with labels_file.open(encoding="utf-8") as f:
    for line in f:
        parts = line.split()

        if len(parts) < 3 or parts[0] != article_id:
            continue

        start, end = map(int, parts[-2:])
        print(f"\n[{start}:{end}]")
        print(article[start:end])
        found += 1

print(f"\nTotal gold spans: {found}")
