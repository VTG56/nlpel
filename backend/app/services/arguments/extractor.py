"""Phase 5 Claim and Evidence Extraction service using fine-tuned ELECTRA models."""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from app.schemas import (
    ArgumentComponent,
    ArgumentExtractSummary,
    ArgumentRelation,
)


CONCRETE_EVIDENCE_PATTERNS = [
    re.compile(r"\b\d+(?:\.\d+)?\s*%"),
    re.compile(r"\b(?:percent|percentage|million|billion|thousand|dollar|\$)\b", re.I),
    re.compile(r"\b(?:19|20)\d{2}\b"),
    re.compile(
        r"\b(?:according to|study|research|survey|report|data|statistics|evidence|"
        r"findings|analysis|university|institute|ministry|department|court|officials)\b",
        re.I,
    ),
    re.compile(r'"[^"]{8,}"'),
]

CONTRAST_MARKERS = re.compile(
    r"\b(?:however|yet|nevertheless|nonetheless|conversely|in contrast|"
    r"on the other hand|although|though|despite|critics argue|critics warn|"
    r"opponents argue|opponents say|skeptics|detractors|some argue|others argue|contrary to)\b",
    re.I,
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "that", "this", "these", "those", "it", "its", "they", "their",
    "them", "we", "our", "you", "your", "he", "she", "his", "her", "has", "have",
    "had", "will", "would", "can", "could", "should", "may", "might", "not",
    "more", "most", "very", "also", "than", "such", "into", "about", "over",
}


def _content_tokens(text: str) -> set:
    words = re.findall(r"[a-zA-Z]{3,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def _jaccard_overlap(text_a: str, text_b: str) -> float:
    toks_a = _content_tokens(text_a)
    toks_b = _content_tokens(text_b)
    if not toks_a or not toks_b:
        return 0.0
    return len(toks_a & toks_b) / len(toks_a | toks_b)


def _has_concrete_evidence(text: str) -> bool:
    return any(p.search(text) for p in CONCRETE_EVIDENCE_PATTERNS)


def _has_contrast_marker(text: str, full_text: str, start: int) -> bool:
    sent_start = max(
        full_text.rfind(".", 0, start),
        full_text.rfind("!", 0, start),
        full_text.rfind("?", 0, start),
        full_text.rfind("\n", 0, start),
    )
    prefix = full_text[sent_start + 1 : start]
    return bool(CONTRAST_MARKERS.search(text) or CONTRAST_MARKERS.search(prefix))


class ArgumentExtractor:
    """Extracts claims, supporting evidence, counterarguments, unsupported assertions, and relations."""

    def __init__(
        self,
        argument_model_path: str,
        stance_model_path: str,
        device_str: str = "cpu",
    ):
        self.base_dir = Path(__file__).resolve().parent.parent.parent.parent
        self.device = torch.device(
            "cuda" if device_str.lower() == "cuda" and torch.cuda.is_available() else "cpu"
        )

        arg_path = self._resolve_path(argument_model_path, "Argument extractor")
        stance_path = self._resolve_path(stance_model_path, "Stance classifier")

        self.arg_tokenizer = AutoTokenizer.from_pretrained(str(arg_path))
        self.arg_model = AutoModelForTokenClassification.from_pretrained(str(arg_path)).to(self.device)
        self.arg_model.eval()

        self.stance_tokenizer = AutoTokenizer.from_pretrained(str(stance_path))
        self.stance_model = AutoModelForSequenceClassification.from_pretrained(str(stance_path)).to(self.device)
        self.stance_model.eval()

    def _resolve_path(self, raw_path: str, label: str) -> Path:
        p = Path(raw_path)
        if not p.is_absolute():
            p = (self.base_dir / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"{label} checkpoint not found at: {p}")
        return p

    @property
    def model_version(self) -> str:
        return "electra-argument-v1.0+perspectrum-stance-v1.0"

    def _predict_bio_spans(self, text: str) -> List[Dict]:
        """Run Model 3A over chunked text and decode character-accurate CLAIM / PREMISE spans."""
        encoded = self.arg_tokenizer(
            text,
            max_length=256,
            truncation=True,
            stride=32,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )

        input_ids = encoded["input_ids"]
        attention_masks = encoded["attention_mask"]
        offsets = encoded["offset_mapping"]
        num_chunks = len(input_ids)

        prob_sum = np.zeros((len(text), 5), dtype=np.float64)
        coverage = np.zeros(len(text), dtype=np.uint16)
        batch_size = 4

        for b_start in range(0, num_chunks, batch_size):
            b_end = min(b_start + batch_size, num_chunks)
            b_ids = torch.tensor(input_ids[b_start:b_end], dtype=torch.long, device=self.device)
            b_masks = torch.tensor(attention_masks[b_start:b_end], dtype=torch.long, device=self.device)

            with torch.inference_mode():
                logits = self.arg_model(input_ids=b_ids, attention_mask=b_masks).logits
                probs = F.softmax(logits.float(), dim=-1).cpu().numpy()

            for local_i in range(b_end - b_start):
                chunk_idx = b_start + local_i
                for tok_i, (c_start, c_end) in enumerate(offsets[chunk_idx]):
                    if attention_masks[chunk_idx][tok_i] == 0:
                        continue
                    if c_start == c_end or c_start >= len(text) or c_end > len(text):
                        continue
                    prob_sum[c_start:c_end] += probs[local_i, tok_i]
                    coverage[c_start:c_end] += 1

        # Fill uncovered whitespace characters using nearest neighbor / leave as 0
        mean_probs = np.zeros_like(prob_sum)
        valid = coverage > 0
        mean_probs[valid] = prob_sum[valid] / coverage[valid, None]

        # Collapse BIO into per-character class: 0=O, 1=PREMISE, 2=CLAIM
        p_o = mean_probs[:, 0]
        p_prem = mean_probs[:, 1] + mean_probs[:, 2]
        p_claim = mean_probs[:, 3] + mean_probs[:, 4]
        b_prem = mean_probs[:, 1]
        b_claim = mean_probs[:, 3]

        char_labels = np.zeros(len(text), dtype=np.int32)
        for i in range(len(text)):
            if not valid[i]:
                char_labels[i] = -1  # whitespace / uncovered
            elif p_claim[i] >= p_prem[i] and p_claim[i] >= p_o[i]:
                char_labels[i] = 2
            elif p_prem[i] > p_claim[i] and p_prem[i] >= p_o[i]:
                char_labels[i] = 1
            else:
                char_labels[i] = 0

        # Propagate across single spaces/newlines inside the same label
        for i in range(1, len(text) - 1):
            if char_labels[i] == -1:
                if text[i] == "\n":
                    char_labels[i] = 0
                elif char_labels[i - 1] in (1, 2):
                    # Look ahead past spaces
                    j = i + 1
                    while j < len(text) and char_labels[j] == -1 and text[j] != "\n":
                        j += 1
                    if j < len(text) and char_labels[j] == char_labels[i - 1]:
                        char_labels[i] = char_labels[i - 1]
                    else:
                        char_labels[i] = 0
                else:
                    char_labels[i] = 0

        # Decode contiguous spans, splitting on B-tag boundary after sentence/clause punctuation
        raw_spans: List[Tuple[int, int, int]] = []
        cur_type = 0
        cur_start = 0

        for i in range(len(text)):
            lbl = char_labels[i]
            if lbl <= 0:
                if cur_type in (1, 2):
                    raw_spans.append((cur_start, i, cur_type))
                    cur_type = 0
                continue

            if cur_type == 0:
                cur_type = lbl
                cur_start = i
            elif lbl != cur_type:
                raw_spans.append((cur_start, i, cur_type))
                cur_type = lbl
                cur_start = i
            else:
                # Split same-type adjacent sentences when B-tag peaks after punctuation
                prev_non_space = text[max(0, i - 3) : i].rstrip()
                b_score = b_prem[i] if lbl == 1 else b_claim[i]
                if prev_non_space.endswith((".", "!", "?", ";", "\n")) and b_score >= 0.35 and (i - cur_start) >= 15:
                    raw_spans.append((cur_start, i, cur_type))
                    cur_start = i

        if cur_type in (1, 2):
            raw_spans.append((cur_start, len(text), cur_type))

        spans: List[Dict] = []
        for s_start, s_end, s_type in raw_spans:
            snippet = text[s_start:s_end]
            l_trim = len(snippet) - len(snippet.lstrip(" \t\n\r,;:"))
            r_trim = len(snippet) - len(snippet.rstrip(" \t\n\r"))
            s_start += l_trim
            s_end -= r_trim
            snippet = text[s_start:s_end]

            # Strip dangling trailing conjunctions/relativizers at span boundaries
            dangling = re.search(r"\s+\b(?:and|or|but|that|which|who)\s*$", snippet, re.I)
            if dangling:
                s_end -= len(dangling.group(0))
                snippet = text[s_start:s_end]

            if len(snippet) < 16 or len(snippet.split()) < 4:
                continue

            type_probs = p_prem[s_start:s_end] if s_type == 1 else p_claim[s_start:s_end]
            valid_slice = valid[s_start:s_end]
            conf = float(np.mean(type_probs[valid_slice])) if np.any(valid_slice) else 0.5
            spans.append(
                {
                    "type": "PREMISE" if s_type == 1 else "CLAIM",
                    "text": snippet,
                    "start": s_start,
                    "end": s_end,
                    "confidence": round(min(max(conf, 0.0), 1.0), 3),
                }
            )
        return spans

    def _predict_stance(self, claim_text: str, candidate_text: str) -> Tuple[str, float]:
        """Predict SUPPORT vs UNDERMINE between a claim and a candidate evidence/counterargument span."""
        inputs = self.stance_tokenizer(
            claim_text,
            candidate_text,
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = self.stance_model(**inputs).logits
            probs = F.softmax(logits.float(), dim=-1).cpu().numpy()[0]
        # 0 = SUPPORT, 1 = UNDERMINE
        if probs[1] > probs[0]:
            return "UNDERMINE", float(probs[1])
        return "SUPPORT", float(probs[0])

    def _select_main_claim_indices(self, spans: List[Dict], text_len: int) -> set:
        claim_indices = [i for i, s in enumerate(spans) if s["type"] == "CLAIM"]
        if not claim_indices:
            return set()
        if len(claim_indices) == 1:
            return {claim_indices[0]}

        scores: Dict[int, float] = {}
        for idx in claim_indices:
            c_text = spans[idx]["text"]
            centrality = sum(
                _jaccard_overlap(c_text, spans[j]["text"])
                for j in range(len(spans))
                if j != idx
            ) / max(len(spans) - 1, 1)
            rel_pos = spans[idx]["start"] / max(text_len, 1)
            pos_bonus = 0.15 if rel_pos < 0.25 or rel_pos > 0.80 else 0.05
            len_bonus = min(len(c_text.split()) / 25.0, 0.15)
            scores[idx] = centrality + pos_bonus + len_bonus + 0.1 * spans[idx]["confidence"]

        top_idx = max(scores, key=lambda k: scores[k])
        return {top_idx}

    def extract(self, text: str) -> Dict:
        if not text.strip():
            empty_summary = ArgumentExtractSummary(
                total_components=0,
                main_claims=0,
                claims=0,
                evidence=0,
                supporting_statements=0,
                counterarguments=0,
                unsupported_assertions=0,
            )
            return {
                "original_text": text,
                "components": [],
                "relations": [],
                "summary": empty_summary,
                "model_version": self.model_version,
                "disclaimer": (
                    "A statement presented as evidence is not automatically proof that its claim is true."
                ),
            }

        raw_spans = self._predict_bio_spans(text)
        main_claim_indices = self._select_main_claim_indices(raw_spans, len(text))

        # Assign preliminary IDs and initial roles
        components_meta: List[Dict] = []
        claim_counter = 0
        premise_counter = 0

        for idx, sp in enumerate(raw_spans):
            if sp["type"] == "CLAIM":
                claim_counter += 1
                role = "main_claim" if idx in main_claim_indices else "claim"
                cid = f"claim_{claim_counter}"
            else:
                premise_counter += 1
                role = "premise"
                cid = f"evidence_{premise_counter}"

            components_meta.append(
                {
                    "id": cid,
                    "raw_type": sp["type"],
                    "role": role,
                    "text": sp["text"],
                    "start": sp["start"],
                    "end": sp["end"],
                    "confidence": sp["confidence"],
                    "is_main": idx in main_claim_indices,
                }
            )

        claims_list = [c for c in components_meta if c["raw_type"] == "CLAIM"]
        main_claims = [c for c in claims_list if c["is_main"]]
        primary_claim = main_claims[0] if main_claims else (claims_list[0] if claims_list else None)

        relations: List[ArgumentRelation] = []
        supported_claim_ids = set()

        # Link each premise to best matching claim and classify SUPPORT vs UNDERMINE
        for comp in components_meta:
            if comp["raw_type"] != "PREMISE":
                continue

            if not claims_list:
                concrete = _has_concrete_evidence(comp["text"])
                comp["role"] = "evidence" if concrete else "supporting_statement"
                comp["has_concrete_evidence"] = concrete
                comp["evidence_note"] = (
                    "Concrete factual/statistical cue detected; verify primary source."
                    if concrete
                    else "Supporting reasoning statement; no explicit citation or data detected."
                )
                continue

            # Score candidate target claims by semantic overlap + proximity
            best_target = None
            best_score = -1.0
            for cl in claims_list:
                overlap = _jaccard_overlap(comp["text"], cl["text"])
                dist = abs(comp["start"] - cl["start"]) / max(len(text), 1)
                proximity = 1.0 - dist
                score = 0.65 * overlap + 0.35 * proximity + (0.08 if cl["is_main"] else 0.0)
                if score > best_score:
                    best_score = score
                    best_target = cl

            stance_label, stance_conf = self._predict_stance(best_target["text"], comp["text"])
            contrastive = _has_contrast_marker(comp["text"], text, comp["start"])

            if (stance_label == "UNDERMINE" and stance_conf >= 0.60) or (
                contrastive and stance_label == "UNDERMINE" and stance_conf >= 0.45
            ):
                comp["role"] = "counterargument"
                comp["has_concrete_evidence"] = _has_concrete_evidence(comp["text"])
                comp["evidence_note"] = (
                    "Challenging/countering statement relative to the linked claim."
                )
                relations.append(
                    ArgumentRelation(
                        source_id=comp["id"],
                        target_id=best_target["id"],
                        relation="challenges",
                        confidence=round(stance_conf, 3),
                    )
                )
            else:
                concrete = _has_concrete_evidence(comp["text"])
                comp["role"] = "evidence" if concrete else "supporting_statement"
                comp["has_concrete_evidence"] = concrete
                comp["evidence_note"] = (
                    "Presented as concrete evidence; verify source accuracy independently."
                    if concrete
                    else "Presented as a supporting statement without explicit statistical/source citation."
                )
                supported_claim_ids.add(best_target["id"])
                relations.append(
                    ArgumentRelation(
                        source_id=comp["id"],
                        target_id=best_target["id"],
                        relation="supports",
                        confidence=round(stance_conf if stance_label == "SUPPORT" else 1.0 - stance_conf, 3),
                    )
                )

        # Link secondary claims to primary claim & detect counter-claims / unsupported assertions
        for comp in components_meta:
            if comp["raw_type"] != "CLAIM":
                continue

            if not comp["is_main"] and primary_claim is not None:
                stance_label, stance_conf = self._predict_stance(primary_claim["text"], comp["text"])
                contrastive = _has_contrast_marker(comp["text"], text, comp["start"])
                if (stance_label == "UNDERMINE" and stance_conf >= 0.65) or (
                    contrastive and stance_label == "UNDERMINE" and stance_conf >= 0.50
                ):
                    comp["role"] = "counterargument"
                    comp["is_supported"] = comp["id"] in supported_claim_ids
                    comp["evidence_note"] = "Counter-claim challenging the main claim."
                    relations.append(
                        ArgumentRelation(
                            source_id=comp["id"],
                            target_id=primary_claim["id"],
                            relation="challenges",
                            confidence=round(stance_conf, 3),
                        )
                    )
                    continue
                else:
                    relations.append(
                        ArgumentRelation(
                            source_id=comp["id"],
                            target_id=primary_claim["id"],
                            relation="elaborates",
                            confidence=round(stance_conf if stance_label == "SUPPORT" else 0.5, 3),
                        )
                    )

            is_sup = comp["id"] in supported_claim_ids
            comp["is_supported"] = is_sup
            if not is_sup:
                if not comp["is_main"]:
                    comp["role"] = "unsupported_assertion"
                comp["evidence_note"] = (
                    "No supporting evidence or premise linked to this assertion in the text."
                )
            else:
                comp["evidence_note"] = "Linked to one or more supporting statements/evidence spans."

        final_components = [
            ArgumentComponent(
                id=c["id"],
                role=c["role"],
                text=c["text"],
                start=c["start"],
                end=c["end"],
                confidence=c["confidence"],
                is_supported=c.get("is_supported"),
                has_concrete_evidence=c.get("has_concrete_evidence"),
                evidence_note=c.get("evidence_note"),
            )
            for c in components_meta
        ]

        summary = ArgumentExtractSummary(
            total_components=len(final_components),
            main_claims=sum(1 for c in final_components if c.role == "main_claim"),
            claims=sum(1 for c in final_components if c.role == "claim"),
            evidence=sum(1 for c in final_components if c.role == "evidence"),
            supporting_statements=sum(1 for c in final_components if c.role == "supporting_statement"),
            counterarguments=sum(1 for c in final_components if c.role == "counterargument"),
            unsupported_assertions=sum(1 for c in final_components if c.is_supported is False),
        )

        return {
            "original_text": text,
            "components": final_components,
            "relations": relations,
            "summary": summary,
            "model_version": self.model_version,
            "disclaimer": (
                "A statement presented as evidence is not automatically proof that its claim is true."
            ),
        }
