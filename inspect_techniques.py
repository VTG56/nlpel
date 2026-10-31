
from pathlib import Path

article_id = "786527921"

data_dir = Path("ml/datasets/semeval2020/datasets")
articles_dir = data_dir / "train-articles"
labels_file = data_dir / "train-task2-TC.labels"

matches = list(articles_dir.glob(f"*{article_id}*"))

if not matches:
    raise FileNotFoundError(f"Article {article_id} not found")

article = matches[0].read_text(encoding="utf-8")

results = []

with labels_file.open(encoding="utf-8") as f:
    for line in f:
        parts = line.split()

        if len(parts) < 4 or parts[0] != article_id:
            continue

        start, end = map(int, parts[-2:])
        technique = " ".join(parts[1:-2])

        results.append((start, end, technique, article[start:end]))

results.sort(key=lambda x: x[0])

for start, end, technique, text in results:
    print(f"\nTechnique: {technique}")
    print(f"Offsets: {start}:{end}")
    print(f"Text: {text}")

print(f"\nTotal technique annotations: {len(results)}")
