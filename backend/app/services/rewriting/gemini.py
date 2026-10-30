import google.generativeai as genai
from typing import List
from app.schemas import DetectedSpan
from app.services.rewriting.base import RewriteProvider

class GeminiRewriteProvider(RewriteProvider):
    """LLM rewriting provider using Google Gemini API."""

    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        # Use gemini-2.5-flash or gemini-1.5-flash
        self.model_name = "gemini-2.5-flash"

    @property
    def provider_name(self) -> str:
        return "gemini-2.5-flash"

    async def rewrite(self, text: str, detections: List[DetectedSpan]) -> str:
        prompt = f"""You are an expert neutral editor and rhetorician.
Your task is to rewrite the provided news article/text to remove unnecessarily loaded, manipulative, or propagandistic wording, while strictly preserving all core factual claims, names, dates, numbers, source attributions, uncertainty, and qualifications.

Rules:
1. Preserve factual claims, statistics, quotes, and attribution.
2. Remove emotionally charged, pejorative, or manipulative phrasing identified in the detections or similar.
3. Do NOT add new facts, sources, or external information.
4. Do NOT introduce counterarguments or alter the author's underlying position.
5. Maintain a professional, objective, and neutral journalistic tone.
6. Return ONLY the final rewritten text without conversational commentary or markdown code block wrappers around the entire response.

Detected manipulative spans for reference:
{[{"text": d.text, "technique": d.technique} for d in detections]}

Original Text:
{text}
"""

        model = genai.GenerativeModel(self.model_name)
        response = model.generate_content(prompt)

        if not response.text:
            raise ValueError("Empty response received from Gemini API.")

        return response.text.strip()
