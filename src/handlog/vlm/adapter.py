"""OpenAI-compatible VLM/LLM adapter (Ollama, vLLM, or swappable server) with privacy guard."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from handlog.core.privacy_guard import PrivacyGuard
from handlog.ingest.video_source import jpeg_to_data_url


class OpenAICompatibleVLMClient:
    """Backend-agnostic client for Ollama / vLLM / OpenAI-compatible chat & vision endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        privacy_guard: PrivacyGuard,
        timeout_sec: float = 20.0,
        temperature: float = 0.1,
        enable_thinking: bool | None = None,
        frequency_penalty: float = 0.2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.privacy_guard = privacy_guard
        self.timeout_sec = timeout_sec
        self.temperature = temperature
        self.enable_thinking = enable_thinking
        self.frequency_penalty = frequency_penalty

    @property
    def completions_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _build_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        jpeg_images: list[bytes] | None = None,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        if jpeg_images:
            user_content: Any = [{"type": "text", "text": user_prompt}]
            for img in jpeg_images:
                user_content.append({"type": "image_url", "image_url": {"url": jpeg_to_data_url(img)}})
        else:
            user_content = user_prompt

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        if self.frequency_penalty and self.frequency_penalty > 0:
            payload["frequency_penalty"] = self.frequency_penalty
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(self.enable_thinking)}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _parse_response(self, data: dict[str, Any], latency_ms: float) -> dict[str, Any]:
        choices = data.get("choices") or []
        content = ""
        if choices:
            content = (choices[0].get("message") or {}).get("content") or ""
        usage = data.get("usage") or {}
        return {
            "content": content,
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "latency_ms": round(latency_ms, 2),
            "model": self.model,
        }

    async def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        payload = self._build_payload(system_prompt, user_prompt, jpeg_images=None, max_tokens=max_tokens, json_mode=json_mode)
        raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.privacy_guard.check_and_record(self.completions_url, "TEXT", len(raw_bytes))

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(self.completions_url, content=raw_bytes, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return self._parse_response(data, (time.perf_counter() - t0) * 1000.0)

    async def chat_vision(
        self,
        system_prompt: str,
        user_prompt: str,
        jpeg_images: list[bytes],
        max_tokens: int = 256,
        json_mode: bool = True,
    ) -> dict[str, Any]:
        payload = self._build_payload(
            system_prompt, user_prompt, jpeg_images=jpeg_images, max_tokens=max_tokens, json_mode=json_mode
        )
        raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.privacy_guard.check_and_record(self.completions_url, "IMAGE", len(raw_bytes))

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(self.completions_url, content=raw_bytes, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return self._parse_response(data, (time.perf_counter() - t0) * 1000.0)

    def chat_vision_sync(
        self,
        system_prompt: str,
        user_prompt: str,
        jpeg_images: list[bytes],
        max_tokens: int = 256,
        json_mode: bool = True,
    ) -> dict[str, Any]:
        payload = self._build_payload(
            system_prompt, user_prompt, jpeg_images=jpeg_images, max_tokens=max_tokens, json_mode=json_mode
        )
        raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.privacy_guard.check_and_record(self.completions_url, "IMAGE", len(raw_bytes))

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(self.completions_url, content=raw_bytes, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return self._parse_response(data, (time.perf_counter() - t0) * 1000.0)
