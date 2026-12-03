import json
from pathlib import Path
import re
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.services.llm.fallback import LLMProvidersUnavailableError, get_llm_manager


class TechniqueClassifier:
    """Classifies detected propaganda spans into 14 SemEval techniques and generates grounded explanations."""

    def __init__(self, model_path: str, label_map_path: str, device_str: str = "cpu"):
        self.base_dir = Path(__file__).resolve().parent.parent.parent.parent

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

        self.device = torch.device(
            "cuda" if device_str.lower() == "cuda" and torch.cuda.is_available() else "cpu"
        )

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
            if (
                current_pos <= start < line_end
                or current_pos < end <= line_end
                or (start <= current_pos and end >= line_end)
            ):
                target_line = line
                break
            current_pos = line_end

        if not target_line:
            ctx_start = max(0, start - 200)
            ctx_end = min(len(text), end + 200)
            target_line = text[ctx_start:ctx_end]

        return target_line

    def generate_local_explanation(
        self, span_text: str, technique: str, confidence: float, context: str
    ) -> str:
        """Deterministic grounded fallback explanation when remote LLM providers are unavailable."""
        display_name = technique.replace("_", " ")
        conf_pct = round(confidence * 100)
        return (
            f"The phrase \"{span_text}\" was classified as '{display_name}' ({conf_pct}% technique confidence). "
            f"This technique relies on persuasive framing or emotive wording within the surrounding passage, "
            f"though interpretation remains context-dependent."
        )

    def _parse_batch_json(self, raw_text: str, expected_count: int) -> Dict[int, str]:
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        parsed = None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
            if obj_match:
                try:
                    parsed = json.loads(obj_match.group(1))
                except json.JSONDecodeError:
                    parsed = None

        mapped: Dict[int, str] = {}
        if isinstance(parsed, dict):
            entries = parsed.get("explanations", parsed)
            if isinstance(entries, dict):
                for k, v in entries.items():
                    if str(k).isdigit() and isinstance(v, str) and len(v.strip()) >= 15:
                        idx = int(k)
                        if 0 <= idx < expected_count:
                            mapped[idx] = v.strip()
                return mapped
            if isinstance(entries, list):
                parsed = entries

        if isinstance(parsed, list):
            for list_idx, entry in enumerate(parsed):
                if isinstance(entry, dict):
                    idx_val = entry.get("index", entry.get("id", list_idx))
                    expl = entry.get("explanation") or entry.get("text")
                    if isinstance(idx_val, (int, str)) and str(idx_val).isdigit():
                        idx = int(idx_val)
                        if 0 <= idx < expected_count and isinstance(expl, str) and len(expl.strip()) >= 15:
                            mapped[idx] = expl.strip()
                elif isinstance(entry, str) and len(entry.strip()) >= 15 and list_idx < expected_count:
                    mapped[list_idx] = entry.strip()
        return mapped

    def generate_explanations_batch(self, span_items: List[Dict]) -> List[Tuple[str, str]]:
        """Generate grounded explanations in a single batched LLM request with per-item local fallback."""
        if not span_items:
            return []

        payload_items = [
            {
                "index": idx,
                "span_text": item["span_text"],
                "technique": item["technique"],
                "context": item["context"][:400],
            }
            for idx, item in enumerate(span_items)
        ]

        prompt = f"""You are an expert computational rhetorician explaining propaganda and manipulation analysis results.
For each span below, write a concise 2-3 sentence explanation of why the detected wording was classified under its assigned technique.

Rules:
1. Explain the rhetorical mechanism in plain language.
2. Explicitly reference the exact detected wording ("span_text").
3. Do NOT invent external facts, claim a statement is objectively false, or assume malicious author intent.
4. Acknowledge context-dependence and uncertainty where appropriate.
5. Return ONLY valid JSON in this exact structure:
{{"explanations": [{{"index": 0, "explanation": "..."}}]}}

Spans:
{json.dumps(payload_items, ensure_ascii=False)}
"""

        parsed_map: Dict[int, str] = {}
        provider_label = "Local fallback"

        try:
            llm_result = get_llm_manager().generate_with_fallback(
                prompt=prompt, task_name="span_explanations_batch"
            )
            parsed_map = self._parse_batch_json(llm_result.text, len(span_items))
            if parsed_map:
                provider_label = llm_result.display_label
        except (LLMProvidersUnavailableError, Exception):
            parsed_map = {}

        results: List[Tuple[str, str]] = []
        for idx, item in enumerate(span_items):
            llm_expl = parsed_map.get(idx)
            if llm_expl:
                results.append((llm_expl, provider_label))
            else:
                local_expl = self.generate_local_explanation(
                    item["span_text"],
                    item["technique"],
                    item["confidence"],
                    item["context"],
                )
                results.append((local_expl, "Local fallback"))

        return results

    def classify_technique(
        self, text: str, span_text: str, start: int, end: int
    ) -> Tuple[str, float, str]:
        """Classify a span using Model B only, returning (technique_display_name, confidence, context)."""
        context = self.get_context(text, start, end)

        inputs = self.tokenizer(
            span_text,
            context,
            max_length=256,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits.float(), dim=-1).cpu().numpy()[0]

        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])
        technique_name = self.id_to_label.get(pred_idx, "Loaded_Language")
        display_name = technique_name.replace("_", " ")

        return display_name, confidence, context

    def classify(self, text: str, span_text: str, start: int, end: int) -> Tuple[str, float, str]:
        """Backward-compatible single-span helper."""
        display_name, confidence, context = self.classify_technique(text, span_text, start, end)
        explanation, _ = self.generate_explanations_batch(
            [{"span_text": span_text, "technique": display_name, "confidence": confidence, "context": context}]
        )[0]
        return display_name, confidence, explanation
