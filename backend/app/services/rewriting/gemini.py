"""Neutral rewriting provider using Gemini primary and Groq fallback."""

import asyncio
from typing import List

from app.schemas import DetectedSpan
from app.services.llm.fallback import LLMGenerationResult, get_llm_manager
from app.services.rewriting.base import RewriteProvider


class GeminiRewriteProvider(RewriteProvider):
    """LLM rewriting provider with factual preservation rules and Gemini -> Groq fallback."""

    def __init__(self, api_key: str = ""):
        self._last_provider = "Gemini"

    @property
    def provider_name(self) -> str:
        return self._last_provider

    def _build_prompt(self, text: str, detections: List[DetectedSpan]) -> str:
        return f"""You are an expert neutral editor and rhetorician.
Your task is to neutralize emotionally loaded, inflammatory, or propagandistic phrasing in the provided article while rigorously preserving its core informational value and meaning.

Rewriting Guidelines:
1. Preserve all factual information, statistics, names, dates, numbers, locations, and organizations.
2. Preserve attribution and distinction between quotes/direct speech and the journalist's narration (do not rewrite quoted statements as journalist narration).
3. Preserve uncertainty, qualifications, conditional statements, and relevant context about consequences or severity (do not erase valid consequences just because they involve emotive words).
4. Replace emotionally charged or manipulative phrasing with measured, objective journalistic wording rather than deleting the underlying information.
5. Do NOT add new facts, sources, or external information.
6. Do NOT introduce counterarguments, alter the author's underlying position, or invert the argument.
7. Maintain professional paragraph structure and tone.
8. Return ONLY the final rewritten text without conversational commentary or markdown wrappers.

Detected manipulative spans for reference:
{[{"text": d.text, "technique": d.technique} for d in detections]}

Original Text:
{text}
"""

    async def rewrite_with_metadata(
        self, text: str, detections: List[DetectedSpan]
    ) -> LLMGenerationResult:
        prompt = self._build_prompt(text, detections)
        manager = get_llm_manager()
        result = await asyncio.to_thread(
            manager.generate_with_fallback, prompt, "neutral_rewrite"
        )
        self._last_provider = result.display_label
        return result

    async def rewrite(self, text: str, detections: List[DetectedSpan]) -> str:
        result = await self.rewrite_with_metadata(text, detections)
        return result.text
