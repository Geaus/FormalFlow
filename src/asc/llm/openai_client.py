from __future__ import annotations

from dataclasses import dataclass
import os
from urllib.parse import urlparse
from typing import Any

import httpx
from openai import OpenAI

VLLM_QWEN3_8B_MODEL = "/home/gxj/models/Qwen/Qwen3-8B"

LLM_PROVIDERS: dict[str, dict[str, Any]] = {
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "llama3.1",
        "api_key": "ollama",
        "trust_env": False,
    },
    "vllm": {
        "base_url": "http://127.0.0.1:8000/v1",
        "model": VLLM_QWEN3_8B_MODEL,
        "api_key": "EMPTY",
        "trust_env": False,
    },
    "siliconflow": {
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "Qwen/Qwen3-8B",
        "api_key_env": "SILICONFLOW_API_KEY",
        "requires_api_key": True,
        "trust_env": False,
    },
}

LLM_PRESETS: dict[str, dict[str, Any]] = {
    "ollama-qwen3-0.6b": {
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen3:0.6b",
        "api_key": "ollama",
        "provider": "ollama",
    },
    "vllm-qwen3-8b": {
        "base_url": "http://127.0.0.1:8000/v1",
        "model": VLLM_QWEN3_8B_MODEL,
        "api_key": "EMPTY",
        "provider": "vllm",
    },
    "siliconflow-qwen3-8b": {
        "provider": "siliconflow",
    },
}


@dataclass(frozen=True)
class LLMConfig:
    model: str
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    provider: str = "custom"
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout: float = 120.0
    trust_env: bool | None = None
    json_mode: bool = True

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
        trust_env: bool | None = None,
        json_mode: bool = True,
    ) -> "LLMConfig":
        if preset not in LLM_PRESETS:
            raise ValueError(f"Unknown LLM preset {preset!r}. Available: {', '.join(sorted(LLM_PRESETS))}")
        values = LLM_PRESETS[preset]
        if "provider" in values and "base_url" not in values:
            return cls.from_provider(
                values["provider"],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                trust_env=trust_env,
                json_mode=json_mode,
            )
        return cls(
            model=values["model"],
            base_url=values["base_url"],
            api_key=values["api_key"],
            provider=values.get("provider", preset),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            trust_env=trust_env if trust_env is not None else values.get("trust_env"),
            json_mode=json_mode,
        )

    @classmethod
    def from_provider(
        cls,
        provider: str,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
        trust_env: bool | None = None,
        json_mode: bool = True,
    ) -> "LLMConfig":
        if provider not in LLM_PROVIDERS:
            raise ValueError(f"Unknown LLM provider {provider!r}. Available: {', '.join(sorted(LLM_PROVIDERS))}")
        values = LLM_PROVIDERS[provider]
        resolved_api_key = api_key
        if resolved_api_key is None and values.get("api_key_env"):
            resolved_api_key = os.getenv(values["api_key_env"])
        if resolved_api_key is None:
            resolved_api_key = values.get("api_key")
        if values.get("requires_api_key") and not resolved_api_key:
            env_name = values.get("api_key_env")
            hint = f" Set {env_name} or pass --api-key." if env_name else " Pass --api-key."
            raise ValueError(f"LLM provider {provider!r} requires an API key.{hint}")
        return cls(
            model=model or values["model"],
            base_url=base_url or values["base_url"],
            api_key=resolved_api_key or "",
            provider=provider,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            trust_env=trust_env if trust_env is not None else values.get("trust_env"),
            json_mode=json_mode,
        )


@dataclass(frozen=True)
class LLMResult:
    content: str
    usage: dict[str, int]


class ChatLLM:
    """Small OpenAI-compatible chat wrapper for Ollama, vLLM, or OpenAI-style servers."""

    def __init__(self, config: LLMConfig):
        self.config = config
        trust_env = _trust_env(config.base_url) if config.trust_env is None else config.trust_env
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.timeout,
            http_client=httpx.Client(trust_env=trust_env, timeout=config.timeout),
        )

    def complete(self, messages: list[dict[str, str]]) -> str:
        return self.complete_with_usage(messages).content

    def complete_with_usage(self, messages: list[dict[str, str]]) -> LLMResult:
        kwargs: dict[str, Any] = {}
        if self.config.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **kwargs,
        )
        usage_obj: Any = getattr(response, "usage", None)
        usage = {
            "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
        }
        return LLMResult(content=response.choices[0].message.content or "", usage=usage)


def _trust_env(base_url: str) -> bool:
    host = urlparse(base_url).hostname
    return host not in {"localhost", "127.0.0.1", "::1"}
