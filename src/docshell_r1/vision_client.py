from __future__ import annotations

import base64
import os
import time
from dataclasses import dataclass
from typing import Any

import requests


@dataclass
class VisionClientConfig:
    provider: str = "openai_compatible"
    model: str = "deepseek-chat"
    api_base: str = "https://api.deepseek.com/v1"
    api_key_env: str = "DEEPSEEK_API_KEY"
    temperature: float = 0.2
    max_tokens: int = 1024
    timeout_s: int = 120
    max_retries: int = 3
    retry_backoff_s: float = 2.0


class VisionClient:
    """Tiny provider adapter for text and image-capable chat models.

    The agent uses OpenAI-style message content blocks internally. This adapter
    passes them through for OpenAI-compatible endpoints and converts them to the
    Anthropic messages wire shape when requested.
    """

    def __init__(self, config: VisionClientConfig):
        self.config = config
        self.api_key = os.environ.get(config.api_key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(f"Missing API key. Set env var ${config.api_key_env} before running.")

    def chat(self, messages: list[dict[str, Any]]) -> str:
        provider = (self.config.provider or "openai_compatible").lower()
        if provider in {"openai", "openai_compatible", "yunwu"}:
            return self._chat_openai_compatible(messages)
        if provider in {"anthropic", "claude"}:
            return self._chat_anthropic(messages)
        raise ValueError(f"Unknown provider: {self.config.provider}")

    def _chat_openai_compatible(self, messages: list[dict[str, Any]]) -> str:
        url = self.config.api_base.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body: dict[str, Any] = {"model": self.config.model, "messages": messages, "stream": False}
        model_lc = (self.config.model or "").lower()
        is_reasoning = model_lc.startswith(("gpt-5", "o1", "o3", "o4"))
        is_claude_gateway = model_lc.startswith("claude-")
        if is_reasoning:
            body["max_completion_tokens"] = self.config.max_tokens
            body["reasoning_effort"] = "minimal"
        else:
            body["max_tokens"] = self.config.max_tokens
            if not is_claude_gateway:
                body["temperature"] = self.config.temperature
        data = self._post_json(url, headers, body)
        return data["choices"][0]["message"]["content"]

    def _chat_anthropic(self, messages: list[dict[str, Any]]) -> str:
        url = self.config.api_base.rstrip("/") + "/v1/messages"
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            if role == "system":
                system_parts.append(_content_to_text(content))
                continue
            converted.append({"role": "assistant" if role == "assistant" else "user", "content": _to_anthropic_blocks(content)})
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": converted,
            "max_tokens": self.config.max_tokens,
        }
        model_lc = (self.config.model or "").lower()
        if "opus-4-8" not in model_lc and "sonnet-4-8" not in model_lc:
            body["temperature"] = self.config.temperature
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        data = self._post_json(url, headers, body)
        chunks = data.get("content", [])
        return "".join(str(chunk.get("text", "")) for chunk in chunks if chunk.get("type") == "text")

    def _post_json(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(self.config.max_retries):
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=self.config.timeout_s)
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                return resp.json()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_backoff_s * (attempt + 1))
        raise RuntimeError(f"Model API call failed after retries: {last_err}")


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _to_anthropic_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return [{"type": "text", "text": str(content)}]
    out: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            out.append({"type": "text", "text": str(block)})
            continue
        if block.get("type") == "text":
            out.append({"type": "text", "text": str(block.get("text", ""))})
        elif block.get("type") == "image_url":
            url = str((block.get("image_url") or {}).get("url", ""))
            media_type, data = _parse_data_url(url)
            if data:
                out.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
    return out or [{"type": "text", "text": ""}]


def _parse_data_url(url: str) -> tuple[str, str]:
    if not url.startswith("data:") or "," not in url:
        return "image/png", ""
    header, data = url.split(",", 1)
    media_type = header[5:].split(";", 1)[0] or "image/png"
    try:
        base64.b64decode(data, validate=True)
    except Exception:
        return media_type, ""
    return media_type, data
