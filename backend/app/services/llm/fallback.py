"""Shared LLM provider manager: Gemini primary with Groq fallback and quota cooldown."""

from dataclasses import dataclass
import logging
import re
import time
from typing import Optional

import google.generativeai as genai
import httpx

from app.config import get_settings

logger = logging.getLogger("rhetoriclens.llm")

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"

_PLACEHOLDER_VALUES = {
    "your-gemini-api-key-here",
    "your-groq-api-key-here",
}


class LLMProvidersUnavailableError(RuntimeError):
    """Raised when neither Gemini nor Groq can fulfill a request."""

    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class LLMGenerationResult:
    text: str
    provider: str  # "gemini" | "groq"
    model: str

    @property
    def display_label(self) -> str:
        name = "Gemini" if self.provider == "gemini" else "Groq"
        return f"{name} ({self.model})"


def _is_configured_key(val: str) -> bool:
    cleaned = (val or "").strip()
    return bool(cleaned and cleaned not in _PLACEHOLDER_VALUES)


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    cls_name = type(exc).__name__.lower()
    return (
        "429" in msg
        or "resourceexhausted" in cls_name
        or "resource_exhausted" in msg
        or "quota" in msg
        or "rate limit" in msg
        or "rate_limit" in msg
        or "too many requests" in msg
    )


def _extract_retry_delay_seconds(exc: Exception, default_seconds: float) -> float:
    msg = str(exc)
    match = re.search(r"retry_delay\s*\{\s*seconds:\s*(\d+)", msg, re.IGNORECASE)
    if not match:
        match = re.search(r"retry in\s+(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
    if match:
        parsed = float(match.group(1))
        return min(max(parsed, 5.0), 300.0)
    return min(max(default_seconds, 5.0), 300.0)


class LLMProviderManager:
    """Coordinates Gemini primary requests, quota cooldowns, and single-attempt Groq fallback."""

    def __init__(self) -> None:
        self._gemini_cooldown_until: float = 0.0

    def reset_cooldown(self) -> None:
        self._gemini_cooldown_until = 0.0

    def is_gemini_in_cooldown(self) -> bool:
        return time.monotonic() < self._gemini_cooldown_until

    def cooldown_remaining_seconds(self) -> float:
        return max(0.0, self._gemini_cooldown_until - time.monotonic())

    def _call_gemini_sync(self, prompt: str, api_key: str, model_name: str, timeout: float) -> str:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt, request_options={"timeout": timeout})
        text = getattr(response, "text", None)
        if not text or not text.strip():
            raise ValueError("Empty response received from Gemini.")
        return text.strip()

    def _call_groq_sync(self, prompt: str, api_key: str, model_name: str, timeout: float) -> str:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        http_timeout = httpx.Timeout(timeout=timeout, connect=min(5.0, timeout))
        with httpx.Client(timeout=http_timeout) as client:
            resp = client.post(GROQ_CHAT_COMPLETIONS_URL, headers=headers, json=payload)

        if resp.status_code >= 400:
            raise RuntimeError(f"Groq HTTP {resp.status_code}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("Empty choices returned by Groq.")
        content = (choices[0].get("message") or {}).get("content") or ""
        if not content.strip():
            raise ValueError("Empty text content returned by Groq.")
        return content.strip()

    def generate_with_fallback(self, prompt: str, task_name: str = "llm_task") -> LLMGenerationResult:
        """Try Gemini first (unless in quota cooldown), then try Groq once if configured."""
        settings = get_settings()
        timeout = float(settings.llm_timeout_seconds)
        has_gemini = _is_configured_key(settings.gemini_api_key)
        has_groq = _is_configured_key(settings.groq_api_key)

        if not has_gemini and not has_groq:
            raise LLMProvidersUnavailableError(
                "No LLM provider key is configured. Set GEMINI_API_KEY or GROQ_API_KEY in backend/.env.",
                status_code=503,
            )

        gemini_failure_reason: Optional[str] = None

        if has_gemini:
            if self.is_gemini_in_cooldown():
                rem = round(self.cooldown_remaining_seconds())
                gemini_failure_reason = f"Gemini quota cooldown active ({rem}s remaining)"
                logger.info("%s: skipping Gemini during active quota cooldown (%ss left).", task_name, rem)
            else:
                try:
                    text = self._call_gemini_sync(
                        prompt=prompt,
                        api_key=settings.gemini_api_key.strip(),
                        model_name=settings.gemini_model,
                        timeout=timeout,
                    )
                    return LLMGenerationResult(
                        text=text,
                        provider="gemini",
                        model=settings.gemini_model,
                    )
                except Exception as exc:
                    if _is_rate_limit_error(exc):
                        cooldown = _extract_retry_delay_seconds(exc, settings.gemini_cooldown_seconds)
                        self._gemini_cooldown_until = time.monotonic() + cooldown
                        gemini_failure_reason = "Gemini rate limit or quota reached"
                        logger.warning(
                            "%s: Gemini rate-limited (%s); activating %ss cooldown.",
                            task_name,
                            type(exc).__name__,
                            round(cooldown),
                        )
                    else:
                        gemini_failure_reason = f"Gemini request failed ({type(exc).__name__})"
                        logger.warning(
                            "%s: Gemini failed (%s); checking Groq fallback.",
                            task_name,
                            type(exc).__name__,
                        )
        else:
            gemini_failure_reason = "Gemini not configured"

        if has_groq:
            try:
                text = self._call_groq_sync(
                    prompt=prompt,
                    api_key=settings.groq_api_key.strip(),
                    model_name=settings.groq_model,
                    timeout=timeout,
                )
                logger.info("%s: served via Groq fallback (%s).", task_name, settings.groq_model)
                return LLMGenerationResult(
                    text=text,
                    provider="groq",
                    model=settings.groq_model,
                )
            except Exception as exc:
                logger.warning(
                    "%s: Groq fallback failed (%s).",
                    task_name,
                    type(exc).__name__,
                )
                raise LLMProvidersUnavailableError(
                    "Neutral rewrite is temporarily unavailable because Gemini and Groq failed or reached quota. Please retry shortly.",
                    status_code=502,
                ) from exc

        raise LLMProvidersUnavailableError(
            f"Provider unavailable ({gemini_failure_reason}). Configure GROQ_API_KEY for fallback or retry shortly.",
            status_code=503 if not has_gemini else 502,
        )


_llm_manager: Optional[LLMProviderManager] = None


def get_llm_manager() -> LLMProviderManager:
    global _llm_manager
    if _llm_manager is None:
        _llm_manager = LLMProviderManager()
    return _llm_manager
