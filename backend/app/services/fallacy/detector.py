"""Phase 6 Logical Fallacy Detection service (independent of Gemini and propaganda labels)."""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

from app.schemas import FallacyDetection, FallacySummary

TARGET_LABELS = ["Ad Hominem", "False Dilemma", "Straw Man"]

EXPLANATIONS = {
    "Ad Hominem": (
        "Evaluated as Ad Hominem: the passage attacks or discredits a person, group, or motive "
        "rather than addressing the substance of the argument."
    ),
    "False Dilemma": (
        "Evaluated as False Dilemma: the passage frames a complex issue as having only two extreme "
        "or mutually exclusive options while ignoring viable alternatives."
    ),
    "Straw Man": (
        "Evaluated as Straw Man: the passage appears to exaggerate, oversimplify, or distort an "
        "opponent's position in order to argue against the distorted version."
    ),
    "No Fallacy": (
        "No target fallacy detected (Ad Hominem, False Dilemma, or Straw Man): the passage reads as "
        "ordinary reasoning, reporting, or commentary within the trained scope."
    ),
}

ABBREVIATIONS = {
    "dr.", "mr.", "mrs.", "ms.", "prof.", "sen.", "rep.", "gov.",
    "pres.", "st.", "jr.", "sr.", "vs.", "etc.", "e.g.", "i.e.", "u.s.",
}
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“(])")


def _split_sentences_with_offsets(text: str) -> List[Dict]:
    """Split text into sentence-level spans preserving exact character offsets and paragraph indices."""
    units: List[Dict] = []
    pos = 0
    for para_idx, para in enumerate(re.split(r"(\n+)", text)):
        if not para:
            continue
        if para.startswith("\n"):
            pos += len(para)
            continue

        # Find sentence boundaries inside this paragraph, skipping common abbreviations
        raw_parts: List[Tuple[int, int]] = []
        last_end = 0
        for m in SENTENCE_SPLIT_RE.finditer(para):
            prefix_token = para[last_end : m.start()].rstrip().split()[-1].lower() if para[last_end : m.start()].strip() else ""
            if prefix_token in ABBREVIATIONS:
                continue
            raw_parts.append((last_end, m.start()))
            last_end = m.end()
        if last_end < len(para):
            raw_parts.append((last_end, len(para)))

        # Merge short fragments (< 18 chars) with neighbor so abbreviations don't fragment
        merged_parts: List[Tuple[int, int]] = []
        for s, e in raw_parts:
            snippet = para[s:e].strip()
            if not snippet:
                continue
            if merged_parts and len(snippet) < 18:
                prev_s, _ = merged_parts[-1]
                merged_parts[-1] = (prev_s, e)
            else:
                merged_parts.append((s, e))

        for s, e in merged_parts:
            raw_slice = para[s:e]
            l_trim = len(raw_slice) - len(raw_slice.lstrip())
            r_trim = len(raw_slice) - len(raw_slice.rstrip())
            abs_start = pos + s + l_trim
            abs_end = pos + e - r_trim
            if abs_end > abs_start:
                units.append(
                    {
                        "paragraph_idx": para_idx,
                        "start": abs_start,
                        "end": abs_end,
                        "text": text[abs_start:abs_end],
                    }
                )
        pos += len(para)

    return units


class FallacyDetector:
    """Lightweight TF-IDF + LogisticRegression classifier for Ad Hominem, False Dilemma, Straw Man, and No Fallacy."""

    def __init__(self, model_dir: str):
        self.base_dir = Path(__file__).resolve().parent.parent.parent.parent
        m_dir = Path(model_dir)
        if not m_dir.is_absolute():
            m_dir = (self.base_dir / m_dir).resolve()

        pipeline_path = m_dir / "fallacy_pipeline.joblib"
        config_path = m_dir / "fallacy_config.json"

        if not pipeline_path.exists() or not config_path.exists():
            raise FileNotFoundError(
                f"Logical fallacy model artifacts not found in: {m_dir}"
            )

        bundle = joblib.load(pipeline_path)
        self.vectorizer = bundle["vectorizer"]
        self.classifier = bundle["classifier"]

        with config_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)

        self._model_version = cfg.get("model_version", "tfidf-logreg-fallacy-v1.0")
        self.id_to_label = {int(k): str(v) for k, v in cfg["id_to_label"].items()}
        self.conf_threshold = float(cfg.get("confidence_threshold", 0.50))
        self.margin_threshold = float(cfg.get("margin_threshold", 0.12))

    @property
    def model_version(self) -> str:
        return self._model_version

    def _score_texts(self, texts: List[str]) -> List[Dict]:
        if not texts:
            return []
        X = self.vectorizer.transform(texts)
        probs_mat = self.classifier.predict_proba(X)
        results: List[Dict] = []

        for row_p in probs_mat:
            sorted_p = np.sort(row_p)[::-1]
            top_idx = int(row_p.argmax())
            top_prob = float(sorted_p[0])
            margin = float(sorted_p[0] - sorted_p[1])
            candidate = self.id_to_label[top_idx]

            abstained = top_prob < self.conf_threshold or margin < self.margin_threshold
            label = "Uncertain" if abstained else candidate
            results.append(
                {
                    "label": label,
                    "candidate_label": candidate,
                    "confidence": round(top_prob, 3),
                    "margin": round(margin, 3),
                    "abstained": abstained,
                    "probabilities": {
                        self.id_to_label[i]: round(float(row_p[i]), 3)
                        for i in range(len(row_p))
                    },
                }
            )
        return results

    def _build_explanation(self, pred: Dict, granularity: str) -> str:
        if pred["abstained"]:
            pct = round(pred["confidence"] * 100)
            return (
                f"Model abstained (Uncertain): top candidate '{pred['candidate_label']}' had "
                f"{pct}% confidence and margin {pred['margin']:.2f}, below the certainty threshold."
            )
        base = EXPLANATIONS.get(pred["label"], "")
        if granularity == "argument":
            return f"{base} Evaluated as a two-sentence argument with its preceding context."
        return base

    def detect(self, text: str) -> Dict:
        if not text.strip():
            return {
                "original_text": text,
                "detections": [],
                "summary": FallacySummary(
                    total_units=0,
                    ad_hominem=0,
                    false_dilemma=0,
                    straw_man=0,
                    uncertain=0,
                    no_fallacy=0,
                ),
                "model_version": self.model_version,
                "supported_labels": TARGET_LABELS,
                "disclaimer": (
                    "Fallacy predictions evaluate sentence/argument units with surrounding context "
                    "where available and abstain when uncertain; they are not proof of intent."
                ),
            }

        units = _split_sentences_with_offsets(text)
        preds = self._score_texts([u["text"] for u in units])

        # Context-aware 2-sentence argument pass when a sentence follows a non-fallacious setup sentence
        final_items: List[Dict] = []
        skip_next = False

        for i, unit in enumerate(units):
            if skip_next:
                skip_next = False
                continue

            pred = preds[i]
            prev_unit = units[i - 1] if i > 0 and units[i - 1]["paragraph_idx"] == unit["paragraph_idx"] else None
            next_unit = units[i + 1] if i + 1 < len(units) and units[i + 1]["paragraph_idx"] == unit["paragraph_idx"] else None

            # Check if combining this non-fallacious/uncertain setup sentence with the next sentence
            # forms a clearer two-sentence argument (e.g., claim + Straw Man distortion)
            if (
                next_unit is not None
                and pred["label"] in ("No Fallacy", "Uncertain")
                and preds[i + 1]["label"] != "Ad Hominem"
            ):
                arg_text = text[unit["start"] : next_unit["end"]]
                arg_pred = self._score_texts([arg_text])[0]
                next_pred = preds[i + 1]

                if (
                    not arg_pred["abstained"]
                    and arg_pred["label"] in TARGET_LABELS
                    and (
                        next_pred["label"] in ("No Fallacy", "Uncertain")
                        or (
                            arg_pred["label"] == next_pred["label"]
                            and arg_pred["confidence"] >= next_pred["confidence"] + 0.05
                        )
                    )
                ):
                    ctx_after = (
                        units[i + 2]["text"]
                        if i + 2 < len(units) and units[i + 2]["paragraph_idx"] == unit["paragraph_idx"]
                        else None
                    )
                    final_items.append(
                        {
                            "id": f"fallacy_{len(final_items) + 1}",
                            "text": arg_text,
                            "start": unit["start"],
                            "end": next_unit["end"],
                            "label": arg_pred["label"],
                            "confidence": arg_pred["confidence"],
                            "abstained": False,
                            "granularity": "argument",
                            "surrounding_context": ctx_after,
                            "explanation": self._build_explanation(arg_pred, "argument"),
                            "probabilities": arg_pred["probabilities"],
                        }
                    )
                    skip_next = True
                    continue

            ctx_parts: List[str] = []
            if prev_unit:
                ctx_parts.append(f"Previous: {prev_unit['text']}")
            if next_unit:
                ctx_parts.append(f"Next: {next_unit['text']}")
            surrounding = " | ".join(ctx_parts) if ctx_parts else None

            final_items.append(
                {
                    "id": f"fallacy_{len(final_items) + 1}",
                    "text": unit["text"],
                    "start": unit["start"],
                    "end": unit["end"],
                    "label": pred["label"],
                    "confidence": pred["confidence"],
                    "abstained": pred["abstained"],
                    "granularity": "sentence",
                    "surrounding_context": surrounding,
                    "explanation": self._build_explanation(pred, "sentence"),
                    "probabilities": pred["probabilities"],
                }
            )

        detections = [FallacyDetection(**item) for item in final_items]
        summary = FallacySummary(
            total_units=len(detections),
            ad_hominem=sum(1 for d in detections if d.label == "Ad Hominem"),
            false_dilemma=sum(1 for d in detections if d.label == "False Dilemma"),
            straw_man=sum(1 for d in detections if d.label == "Straw Man"),
            uncertain=sum(1 for d in detections if d.label == "Uncertain"),
            no_fallacy=sum(1 for d in detections if d.label == "No Fallacy"),
        )

        return {
            "original_text": text,
            "detections": detections,
            "summary": summary,
            "model_version": self.model_version,
            "supported_labels": TARGET_LABELS,
            "disclaimer": (
                "Fallacy predictions evaluate sentence/argument units with surrounding context "
                "where available and abstain when uncertain; they are not proof of intent."
            ),
        }
