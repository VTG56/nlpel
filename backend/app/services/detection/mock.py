import re
from typing import List
from app.schemas import DetectedSpan
from app.services.detection.base import DetectionProvider

class MockDetectionProvider(DetectionProvider):
    """Mock detection provider returning realistic structured spans for development and testing."""

    @property
    def model_version(self) -> str:
        return "mock-deberta-propaganda-v0.1.0"

    @property
    def is_mock(self) -> bool:
        return True

    def detect(self, text: str) -> List[DetectedSpan]:
        detections: List[DetectedSpan] = []

        # Define some realistic patterns / heuristics for mock detection
        patterns = [
            (
                r"\b(corrupt|radical|extremist|traitors|cronies|puppet|propaganda|fraudulent)\b",
                "Name Calling/Labeling",
                "Uses highly charged pejorative terms to attach a negative label without providing objective evidence."
            ),
            (
                r"\b(catastrophe|disaster|threat|collapse|doomed|emergency|crisis|danger)\b",
                "Appeal to Fear",
                "Amplifies anxiety and panic by framing outcomes as catastrophic disasters."
            ),
            (
                r"\b(everyone knows|obviously|clearly|undeniably|nobody can deny|it is certain)\b",
                "Loaded Language",
                "Presents debatable assertions as absolute universal truths to pressure reader agreement."
            ),
            (
                r"\b(experts agree|scientists say|studies prove|authorities confirm)\b",
                "Appeal to Authority",
                "Invokes anonymous or generalized authority figures to lend unverified claims artificial weight."
            ),
            (
                r"\b(either you're with us|no alternative|only two choices|black or white)\b",
                "Black-and-White Fallacy",
                "Reduces a complex spectrum of possibilities into two extreme opposing alternatives."
            ),
            (
                r"\b(so-called|allegedly supposed|questionable motive|supposedly)\b",
                "Doubt",
                "Casts suspicion on credible statements or actors using subtle qualifying insinuations."
            )
        ]

        seen_spans = set()

        for pattern, technique, explanation in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                start, end = match.span()
                # Avoid overlapping duplicate spans
                overlap = False
                for s, e in seen_spans:
                    if not (end <= s or start >= e):
                        overlap = True
                        break
                if overlap:
                    continue

                seen_spans.add((start, end))
                span_text = text[start:end]

                # Deterministic pseudo-confidence based on start position
                confidence = round(0.70 + ((start % 25) / 100.0), 2)
                if confidence > 0.95:
                    confidence = 0.94

                detections.append(
                    DetectedSpan(
                        text=span_text,
                        start=start,
                        end=end,
                        technique=technique,
                        detection_confidence=confidence,
                        technique_confidence=confidence,
                        explanation=explanation,
                        explanation_provider="Local fallback",
                    )
                )

        # Sort detections by start offset
        detections.sort(key=lambda d: d.start)
        return detections
