import numpy as np
import torch
from pathlib import Path
from typing import List
from contextlib import nullcontext

from transformers import AutoTokenizer, AutoModelForTokenClassification

from app.schemas import DetectedSpan
from app.services.detection.base import DetectionProvider
from app.services.detection.technique import TechniqueClassifier

class DebertaDetectionProvider(DetectionProvider):
    """Real DeBERTa token-classification model for propaganda span detection + technique classification."""

    def __init__(self, detection_model_path: str, technique_model_path: str, technique_label_map_path: str, device_str: str = "cpu", threshold: float = 0.40):
        self.base_dir = Path(__file__).resolve().parent.parent.parent.parent # D:/Engineering/5th sem/NLP/nlpel
        self.threshold = threshold

        # Resolve detection model path
        d_path = Path(detection_model_path)
        if not d_path.is_absolute():
            d_path = (self.base_dir / d_path).resolve()

        if not d_path.exists():
            raise FileNotFoundError(
                f"Binary propaganda detection model checkpoint not found at: {d_path}. "
                "Please verify model artifact installation."
            )

        self.device = torch.device("cuda" if device_str.lower() == "cuda" and torch.cuda.is_available() else "cpu")
        self.use_fp16 = self.device.type == "cuda"

        print(f"Loading Binary Propaganda Detector from {d_path} on device {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(str(d_path))
        self.model = AutoModelForTokenClassification.from_pretrained(str(d_path))
        self.model.to(self.device)
        self.model.eval()

        # Initialize Technique Classifier (Model B)
        self.technique_classifier = TechniqueClassifier(
            model_path=technique_model_path,
            label_map_path=technique_label_map_path,
            device_str=device_str
        )

    @property
    def model_version(self) -> str:
        return "deberta-propaganda-v1.0"

    @property
    def is_mock(self) -> bool:
        return False

    def detect(self, text: str) -> List[DetectedSpan]:
        if not text.strip():
            return []

        max_length = 384
        stride = 64
        batch_size = 2

        encoded = self.tokenizer(
            text,
            max_length=max_length,
            truncation=True,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )

        input_ids = encoded["input_ids"]
        attention_masks = encoded["attention_mask"]
        offsets = encoded["offset_mapping"]
        num_chunks = len(input_ids)

        probability_sum = np.zeros(len(text), dtype=np.float64)
        coverage_count = np.zeros(len(text), dtype=np.uint16)

        for batch_start in range(0, num_chunks, batch_size):
            batch_end = min(batch_start + batch_size, num_chunks)
            batch_ids = torch.tensor(
                input_ids[batch_start:batch_end], dtype=torch.long, device=self.device
            )
            batch_masks = torch.tensor(
                attention_masks[batch_start:batch_end], dtype=torch.long, device=self.device
            )

            with torch.inference_mode():
                autocast_context = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if self.use_fp16 else nullcontext()
                )
                with autocast_context:
                    logits = self.model(
                        input_ids=batch_ids,
                        attention_mask=batch_masks,
                    ).logits
                    token_probs = torch.softmax(logits.float(), dim=-1)[:, :, 1]

            token_probs = token_probs.cpu().numpy()

            for chunk_idx in range(batch_end - batch_start):
                global_chunk_idx = batch_start + chunk_idx
                chunk_probs = token_probs[chunk_idx]
                chunk_offsets = offsets[global_chunk_idx]
                chunk_mask = attention_masks[chunk_idx]
                if hasattr(chunk_mask, "cpu"):
                    chunk_mask = chunk_mask.cpu().numpy()
                else:
                    chunk_mask = np.array(chunk_mask)

                for token_i, (char_start, char_end) in enumerate(chunk_offsets):
                    if chunk_mask[token_i] == 0:
                        continue
                    if char_start == char_end:
                        continue
                    if char_start >= len(text) or char_end > len(text):
                        continue

                    prob = chunk_probs[token_i]
                    probability_sum[char_start:char_end] += prob
                    coverage_count[char_start:char_end] += 1

        # Average probabilities
        valid_mask = coverage_count > 0
        mean_probs = np.zeros_like(probability_sum)
        mean_probs[valid_mask] = probability_sum[valid_mask] / coverage_count[valid_mask]

        binary_mask = (mean_probs >= self.threshold).astype(np.uint8)

        # Convert binary mask contiguous regions into character spans
        spans = []
        in_span = False
        start_idx = 0

        for i, val in enumerate(binary_mask):
            if val == 1 and not in_span:
                in_span = True
                start_idx = i
            elif val == 0 and in_span:
                in_span = False
                end_idx = i
                if end_idx - start_idx >= 3:  # minimum span length filter
                    spans.append((start_idx, end_idx))

        if in_span:
            end_idx = len(binary_mask)
            if end_idx - start_idx >= 3:
                spans.append((start_idx, end_idx))

        raw_classified = []

        for start, end in spans:
            span_text = text[start:end]
            if not span_text.strip():
                continue

            # Trim leading/trailing whitespace artifacts from span boundaries while adjusting start/end accurately
            l_strip_len = len(span_text) - len(span_text.lstrip())
            r_strip_len = len(span_text) - len(span_text.rstrip())
            start += l_strip_len
            end -= r_strip_len
            span_text = text[start:end]

            if not span_text.strip() or len(span_text) < 2:
                continue

            # Calculate detection confidence (Model A average probability across span)
            span_probs = mean_probs[start:end]
            detection_conf = float(np.mean(span_probs)) if len(span_probs) > 0 else self.threshold

            # Classify technique using Model B
            technique, technique_conf, context = self.technique_classifier.classify_technique(
                text, span_text, start, end
            )
            raw_classified.append(
                {
                    "span_text": span_text,
                    "start": start,
                    "end": end,
                    "technique": technique,
                    "detection_conf": detection_conf,
                    "confidence": technique_conf,
                    "context": context,
                }
            )

        explanations = self.technique_classifier.generate_explanations_batch(raw_classified)

        detected_spans: List[DetectedSpan] = []
        for item, (explanation, explanation_provider) in zip(raw_classified, explanations):
            detected_spans.append(
                DetectedSpan(
                    text=item["span_text"],
                    start=item["start"],
                    end=item["end"],
                    technique=item["technique"],
                    detection_confidence=round(item["detection_conf"], 2),
                    technique_confidence=round(item["confidence"], 2),
                    explanation=explanation,
                    explanation_provider=explanation_provider,
                )
            )

        return detected_spans
