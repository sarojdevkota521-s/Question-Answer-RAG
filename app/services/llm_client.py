"""Lightweight LLM JSON helper shared by reranking and answer generation."""

import json
import re
import time
from typing import Any

from app.config import Settings

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite")


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM response string."""
    cleaned = raw_text.strip()
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        cleaned = match.group(1)
    elif not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from LLM response.")
    return data


class LLMClient:
    """Thin wrapper over Gemini or Groq chat generation returning parsed JSON."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.LLM_PROVIDER.lower().strip()
        self.model_name = settings.LLM_MODEL
        self._gemini_client: Any = None

    def is_configured(self) -> bool:
        """Return True if an API key is available for the active or fallback provider."""
        return bool(
            (self.provider == "gemini" and self.settings.GOOGLE_API_KEY)
            or (self.provider == "groq" and self.settings.GROQ_API_KEY)
            or self.settings.GOOGLE_API_KEY
            or self.settings.GROQ_API_KEY
        )

    def _get_gemini_client(self) -> Any:
        """Lazily initialize and reuse the Google GenAI client."""
        if self._gemini_client is None:
            from google import genai

            if not self.settings.GOOGLE_API_KEY:
                raise RuntimeError("GOOGLE_API_KEY is not configured.")
            self._gemini_client = genai.Client(api_key=self.settings.GOOGLE_API_KEY.get_secret_value())
        return self._gemini_client

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        """Invoke Google GenAI SDK with JSON response mode and transient fallback."""
        from google.genai import types

        client = self._get_gemini_client()
        primary = self.model_name if "gemini" in self.model_name.lower() else _GEMINI_FALLBACK_MODELS[0]
        candidate_models = [primary] + [m for m in _GEMINI_FALLBACK_MODELS if m != primary]

        last_exc: Exception | None = None
        for model in candidate_models:
            for attempt in range(2):
                try:
                    response = client.models.generate_content(
                        model=model,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=0.0,
                            response_mime_type="application/json",
                        ),
                    )
                    return response.text or "{}"
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc)
                    if "503" in msg or "429" in msg or "UNAVAILABLE" in msg:
                        time.sleep(0.5 * (attempt + 1))
                        continue
                    break

        raise RuntimeError(f"Gemini request failed: {last_exc}") from last_exc

    def _call_groq(self, system_prompt: str, user_prompt: str) -> str:
        """Invoke Groq SDK with JSON object response mode."""
        from groq import Groq

        if not self.settings.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not configured.")

        client = Groq(api_key=self.settings.GROQ_API_KEY.get_secret_value())
        model = self.model_name if "gemini" not in self.model_name.lower() else "llama-3.1-8b-instant"
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return response.choices[0].message.content or "{}"
        except Exception as exc:
            raise RuntimeError(f"Groq request failed: {exc}") from exc

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Call the configured LLM provider and parse its JSON response."""
        if self.provider == "groq" and self.settings.GROQ_API_KEY:
            raw = self._call_groq(system_prompt, user_prompt)
        elif self.settings.GOOGLE_API_KEY:
            raw = self._call_gemini(system_prompt, user_prompt)
        elif self.settings.GROQ_API_KEY:
            raw = self._call_groq(system_prompt, user_prompt)
        else:
            raise RuntimeError("No LLM API key is configured (set GOOGLE_API_KEY or GROQ_API_KEY).")

        return parse_json_object(raw)
