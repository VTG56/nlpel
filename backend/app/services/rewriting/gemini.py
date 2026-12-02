import google.generativeai as genai
from typing import List
from app.schemas import DetectedSpan
from app.services.rewriting.base import RewriteProvider

class GeminiRewriteProvider(RewriteProvider):
    """LLM rewriting provider using Google Gemini API with robust neutrality and fact-preservation rules."""

    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self.model_name = "gemini-3.6-flash"

    @property
    def provider_name(self) -> str:
        return "gemini-3.6-flash"

    async def rewrite(self, text: str, detections: List[DetectedSpan]) -> str:
        prompt = f"""You are an expert neutral editor and rhetorician.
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

        model = genai.GenerativeModel(self.model_name)
        response = model.generate_content(prompt, request_options={"timeout": 30})

        if not response.text:
            raise ValueError("Empty response received from Gemini API.")

        return response.text.strip()
