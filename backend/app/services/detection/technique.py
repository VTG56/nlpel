import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import google.generativeai as genai
from app.config import get_settings

class TechniqueClassifier:
    """Classifies detected propaganda spans into 14 SemEval techniques and generates grounded explanations."""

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
            self.label_map = {str(k): int(v) for k, v in raw_map.items()}
            self.id_to_label = {int(v): str(k) for k, v in raw_map.items()}

    def get_context(self, text: str, start: int, end: int) -> str:
        """Extract surrounding sentence or line context for the span."""
        sentences = text.split("\n")
        target_line = ""
        current_pos = 0
        for line in sentences:
            line_end = current_pos + len(line) + 1
            if current_pos <= start < line_end or current_pos < end <= line_end or (start <= current_pos and end >= line_end):
                target_line = line
                break
            current_pos = line_end

        if not target_line:
            ctx_start = max(0, start - 200)
            ctx_end = min(len(text), end + 200)
            target_line = text[ctx_start:ctx_end]

        return target_line

    def generate_explanation(self, span_text: str, technique: str, confidence: float, context: str) -> str:
        """Generate a grounded explanation using Gemini if available, or a smart deterministic fallback."""
        settings = get_settings()
        if settings.gemini_api_key and settings.gemini_api_key != "your-gemini-api-key-here":
            try:
                genai.configure(api_key=settings.gemini_api_key)
                model = genai.GenerativeModel("gemini-3.6-flash")
                prompt = f"""You are an expert computational rhetorician explaining propaganda and manipulation analysis results.
Explain why the detected text span was classified under the rhetorical technique "{technique}".

Rules:
1. Explain the rhetorical mechanism in plain language.
2. Explicitly reference the actual detected wording: "{span_text}".
3. Avoid inventing facts, intentions, or claiming the author deliberately manipulated readers maliciously.
4. Acknowledge context-dependence and uncertainty where appropriate.
5. Keep the explanation concise (2-3 sentences).

Context where the span appears:
"{context}"

Return ONLY the concise explanation paragraph.
"""
                response = model.generate_content(prompt, request_options={"timeout": 10})
                if response and response.text:
                    return response.text.strip()
            except Exception:
                pass

        # Smart deterministic fallback explanation
        display_name = technique.replace("_", " ")
        conf_pct = round(confidence * 100)
        return (
            f"The phrase \"{span_text}\" was classified as '{display_name}' ({conf_pct}% confidence). "
            f"This technique involves persuasive phrasing that shapes reader perception through loaded framing or emotional appeal, "
            f"though interpretation depends on the surrounding argumentative context."
        )

    def classify(self, text: str, span_text: str, start: int, end: int) -> Tuple[str, float, str]:
        """Classify a span given the full text and span boundaries, returning (technique, confidence, explanation)."""
        context = self.get_context(text, start, end)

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
        display_name = technique_name.replace("_", " ")

        explanation = self.generate_explanation(span_text, display_name, confidence, context)

        return display_name, confidence, explanation
