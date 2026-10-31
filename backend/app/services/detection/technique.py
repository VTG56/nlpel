import json
from pathlib import Path
from typing import Dict, Any, Tuple
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class TechniqueClassifier:
    """Classifies detected propaganda spans into 14 SemEval techniques."""

    def __init__(self, model_path: str, label_map_path: str, device_str: str = "cpu"):
        self.base_dir = Path(__file__).resolve().parent.parent.parent.parent # D:/Engineering/5th sem/NLP/nlpel

        # Resolve paths
        m_path = Path(model_path)
        if not m_path.is_absolute():
            m_path = (self.base_dir / m_path).resolve()

        l_path = Path(label_map_path)
        if not l_path.is_absolute():
            l_path = (self.base_dir / l_path).resolve()

        if not m_path.exists():
            raise FileNotFoundError(f"Technique model checkpoint not found at: {m_path}")
        if not l_path.exists():
            raise FileNotFoundError(f"Technique label map not found at: {l_path}")

        self.device = torch.device("cuda" if device_str.lower() == "cuda" and torch.cuda.is_available() else "cpu")

        print(f"Loading Technique Classifier from {m_path} on device {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(str(m_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(m_path))
        self.model.to(self.device)
        self.model.eval()

        with open(l_path, "r", encoding="utf-8") as f:
            raw_map = json.load(f)
            # Ensure name -> int mapping
            self.label_map = {str(k): int(v) for k, v in raw_map.items()}
            self.id_to_label = {int(v): str(k) for k, v in raw_map.items()}

    def get_context(self, text: str, start: int, end: int, radius_sentences: int = 1) -> str:
        """Extract surrounding sentence context for the span."""
        # Simple sentence splitting or paragraph/line fallback
        sentences = text.split("\n")
        # Find which line contains the span
        target_line = ""
        current_pos = 0
        for line in sentences:
            line_end = current_pos + len(line) + 1 # +1 for newline
            if current_pos <= start < line_end or current_pos < end <= line_end or (start <= current_pos and end >= line_end):
                target_line = line
                break
            current_pos = line_end

        if not target_line:
            # Fallback to surrounding window around start
            ctx_start = max(0, start - 200)
            ctx_end = min(len(text), end + 200)
            target_line = text[ctx_start:ctx_end]

        return target_line

    def classify(self, text: str, span_text: str, start: int, end: int) -> Tuple[str, float, str]:
        """Classify a span given the full text and span boundaries."""
        context = self.get_context(text, start, end)

        # Paired input format: text_a = span_text, text_b = context
        inputs = self.tokenizer(
            span_text,
            context,
            max_length=256,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits.float(), dim=-1).cpu().numpy()[0]

        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])
        technique_name = self.id_to_label.get(pred_idx, "Loaded_Language")

        # Clean up technique name for display
        display_name = technique_name.replace("_", " ")

        explanation = (
            f"Classified as '{display_name}' with {round(confidence * 100)}% confidence "
            f"based on paired span and context analysis."
        )

        return display_name, confidence, explanation
