"""Unified async LLM and Embedding client supporting Gemini, OpenAI, and local fallback."""

from typing import Any, Dict, List, Optional

import httpx

from app.config import settings


class LLMClient:
    """Async adapter for Gemini and OpenAI REST APIs with safe fallback reporting."""

    def __init__(self, provider: str = "gemini", api_key: str = "") -> None:
        self.provider = (provider or settings.llm_provider).lower()
        self.api_key = (api_key or settings.llm_api_key or "").strip()

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> Dict[str, Any]:
        """Call the configured LLM provider; return text plus provider telemetry."""
        if not self.api_key:
            return {
                "ok": False,
                "mode": "local-fallback",
                "provider": "assistly-local-reasoner",
                "text": "",
                "error": "No external LLM API key configured.",
            }

        if self.provider == "openai":
            return await self._call_openai(system_prompt, user_prompt, temperature, max_tokens)
        return await self._call_gemini(system_prompt, user_prompt, temperature, max_tokens)

    async def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Dict[str, Any]:
        model = settings.gemini_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(url, params={"key": self.api_key}, json=payload)
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "mode": "local-fallback",
                    "provider": f"gemini:{model}",
                    "text": "",
                    "error": f"Gemini HTTP {resp.status_code}: {resp.text[:180]}",
                }
            data = resp.json()
            candidates = data.get("candidates") or []
            parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
            text = "\n".join(p.get("text", "") for p in parts).strip()
            if not text:
                return {
                    "ok": False,
                    "mode": "local-fallback",
                    "provider": f"gemini:{model}",
                    "text": "",
                    "error": "Gemini returned an empty response.",
                }
            return {
                "ok": True,
                "mode": "api-key-live",
                "provider": f"gemini:{model}",
                "text": text,
                "error": "",
            }
        except Exception as exc:
            return {
                "ok": False,
                "mode": "local-fallback",
                "provider": f"gemini:{model}",
                "text": "",
                "error": f"Gemini request error: {exc}",
            }

    async def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Dict[str, Any]:
        model = settings.openai_model
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "mode": "local-fallback",
                    "provider": f"openai:{model}",
                    "text": "",
                    "error": f"OpenAI HTTP {resp.status_code}: {resp.text[:180]}",
                }
            data = resp.json()
            text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            if not text:
                return {
                    "ok": False,
                    "mode": "local-fallback",
                    "provider": f"openai:{model}",
                    "text": "",
                    "error": "OpenAI returned an empty response.",
                }
            return {
                "ok": True,
                "mode": "api-key-live",
                "provider": f"openai:{model}",
                "text": text,
                "error": "",
            }
        except Exception as exc:
            return {
                "ok": False,
                "mode": "local-fallback",
                "provider": f"openai:{model}",
                "text": "",
                "error": f"OpenAI request error: {exc}",
            }

    async def embed_text(self, text: str) -> Optional[List[float]]:
        """Fetch a dense embedding vector when an external API key is active."""
        if not self.api_key or not text.strip():
            return None

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                if self.provider == "openai":
                    resp = await client.post(
                        "https://api.openai.com/v1/embeddings",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json={"model": "text-embedding-3-small", "input": text[:4000]},
                    )
                    if resp.status_code == 200:
                        return resp.json()["data"][0]["embedding"]
                else:
                    resp = await client.post(
                        "https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:embedContent",
                        params={"key": self.api_key},
                        json={"content": {"parts": [{"text": text[:4000]}]}},
                    )
                    if resp.status_code == 200:
                        return (resp.json().get("embedding") or {}).get("values")
        except Exception:
            return None
        return None
