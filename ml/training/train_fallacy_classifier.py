"""Evaluate lightweight scikit-learn baselines for Phase 6 Logical Fallacy Detection."""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import FeatureUnion

SEED = 42
LABEL_MAP = {
    "No Fallacy": 0,
    "Ad Hominem": 1,
    "False Dilemma": 2,
    "Straw Man": 3,
}
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
TARGET_NAMES = [ID_TO_LABEL[i] for i in range(4)]

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets" / "fallacy"
MODEL_DIR = BASE_DIR / "models" / "tfidf-fallacy-classifier" / "best"
EVAL_DIR = BASE_DIR / "evaluation" / "fallacy_detection"


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict:
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3], zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0
    )
    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    per_class = {
        ID_TO_LABEL[idx]: {
            "precision": round(float(p[idx]), 4),
            "recall": round(float(r[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(support[idx]),
        }
        for idx in range(4)
    }
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist(),
        "report": classification_report(
            y_true, y_pred, labels=[0, 1, 2, 3], target_names=TARGET_NAMES, zero_division=0, digits=4
        ),
    }


def evaluate_abstention(probs: np.ndarray, y_true: List[int], conf_t: float, margin_t: float) -> Dict:
    ans_true, ans_pred = [], []
    abstained = 0
    for i, row_p in enumerate(probs):
        sorted_p = np.sort(row_p)[::-1]
        if float(sorted_p[0]) < conf_t or float(sorted_p[0] - sorted_p[1]) < margin_t:
            abstained += 1
        else:
            ans_true.append(y_true[i])
            ans_pred.append(int(row_p.argmax()))
    return {
        "confidence_threshold": conf_t,
        "margin_threshold": margin_t,
        "total_samples": len(y_true),
        "abstained_count": abstained,
        "coverage": round(len(ans_pred) / max(len(y_true), 1), 4),
        "answered_metrics": compute_metrics(ans_true, ans_pred) if ans_pred else {},
    }


def main() -> None:
    with (DATA_DIR / "train.json").open("r", encoding="utf-8") as f:
        train_rows = json.load(f)
    with (DATA_DIR / "dev.json").open("r", encoding="utf-8") as f:
        dev_rows = json.load(f)
    with (DATA_DIR / "test.json").open("r", encoding="utf-8") as f:
        test_rows = json.load(f)
    with (DATA_DIR / "test_other_fallacies.json").open("r", encoding="utf-8") as f:
        other_test_rows = json.load(f)

    x_train = [r["text"] for r in train_rows]
    y_train = [LABEL_MAP[r["label"]] for r in train_rows]
    x_dev = [r["text"] for r in dev_rows]
    y_dev = [LABEL_MAP[r["label"]] for r in dev_rows]
    x_test = [r["text"] for r in test_rows]
    y_test = [LABEL_MAP[r["label"]] for r in test_rows]

    # Word (1-3) + Char-wb (3-5) TF-IDF + class-weighted LogisticRegression
    best_cfg = None
    best_dev_f1 = -1.0
    best_pipeline = None

    for c_val in [1.0, 2.0, 4.0]:
        for cw in ["balanced", {0: 1.0, 1: 2.5, 2: 1.8, 3: 3.5}]:
            features = FeatureUnion(
                [
                    ("word", TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=30000, sublinear_tf=True)),
                    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=30000, sublinear_tf=True)),
                ]
            )
            X_tr = features.fit_transform(x_train)
            X_dv = features.transform(x_dev)
            clf = LogisticRegression(C=c_val, max_iter=1500, class_weight=cw, random_state=SEED)
            clf.fit(X_tr, y_train)
            dev_preds = clf.predict(X_dv).tolist()
            dev_m = compute_metrics(y_dev, dev_preds)
            print(f"C={c_val} cw={cw} -> dev_macro_f1={dev_m['macro_f1']} acc={dev_m['accuracy']}")
            if dev_m["macro_f1"] > best_dev_f1:
                best_dev_f1 = dev_m["macro_f1"]
                best_cfg = {"C": c_val, "class_weight": str(cw)}
                best_pipeline = (features, clf, dev_m)

    features, clf, dev_metrics = best_pipeline
    X_te = features.transform(x_test)
    test_probs = clf.predict_proba(X_te)
    test_preds = test_probs.argmax(axis=-1).tolist()
    test_metrics = compute_metrics(y_test, test_preds)

    # Tune abstention thresholds on dev
    X_dv = features.transform(x_dev)
    dev_probs = clf.predict_proba(X_dv)
    conf_t, margin_t = 0.50, 0.12
    dev_abs = evaluate_abstention(dev_probs, y_dev, conf_t, margin_t)
    test_abs = evaluate_abstention(test_probs, y_test, conf_t, margin_t)

    # Behavior on other non-target test fallacies (841)
    X_other = features.transform([r["text"] for r in other_test_rows])
    other_probs = clf.predict_proba(X_other)
    other_dist = Counter()
    for row_p in other_probs:
        sorted_p = np.sort(row_p)[::-1]
        if float(sorted_p[0]) < conf_t or float(sorted_p[0] - sorted_p[1]) < margin_t:
            other_dist["Uncertain"] += 1
        else:
            other_dist[ID_TO_LABEL[int(row_p.argmax())]] += 1

    print("\nBest config:", best_cfg)
    print("=== HELD-OUT TEST REPORT (All 467 samples) ===")
    print(test_metrics["report"])
    print("Abstention eval on test:", json.dumps(test_abs, indent=2))
    print("Other non-target test fallacies (841):", dict(other_dist))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": features, "classifier": clf}, MODEL_DIR / "fallacy_pipeline.joblib")
    with (MODEL_DIR / "fallacy_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model_type": "tfidf_word_char_logreg",
                "model_version": "tfidf-logreg-fallacy-v1.0",
                "best_config": best_cfg,
                "label_map": LABEL_MAP,
                "id_to_label": ID_TO_LABEL,
                "confidence_threshold": conf_t,
                "margin_threshold": margin_t,
            },
            f,
            indent=2,
        )

    with (EVAL_DIR / "test_results.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model_type": "tfidf_word_char_logreg",
                "best_config": best_cfg,
                "dev_metrics": dev_metrics,
                "dev_with_abstention": dev_abs,
                "test_metrics": test_metrics,
                "test_with_abstention": test_abs,
                "other_fallacies_behavior": dict(other_dist),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
