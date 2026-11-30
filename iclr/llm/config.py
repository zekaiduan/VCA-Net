

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass, field
from typing import Type, TypeVar
from urllib.parse import urlsplit, urlunsplit


DEFAULT_MODEL = "Qwen2.5-32B-Instruct-AWQ"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"


@dataclass
class LLMConfig:
    pass






    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", DEFAULT_MODEL))
    base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL))
    api_key: str = field(
        default_factory=lambda: os.getenv("LLM_API_KEY", "EMPTY") or "EMPTY",
        repr=False,
    )
    max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "8192")))
    max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "1")))
    request_timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "300")))
    top_p: float = field(default_factory=lambda: float(os.getenv("LLM_TOP_P", "0.8")))
    repetition_penalty: float = field(
        default_factory=lambda: float(os.getenv("LLM_REPETITION_PENALTY", "1.05"))
    )

    def validate(self) -> None:
        self.model = self.model.strip()
        if not self.model:
            raise ValueError("LLM_MODEL / --model must not be empty.")
        url = urlsplit(self.base_url.strip())
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError("LLM_BASE_URL must be an HTTP(S) API base URL, e.g. http://HOST:8000/v1.")
        
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("Use a plain API base URL; put authentication in LLM_API_KEY.")
        try:
            _ = url.port
        except ValueError as exc:
            raise ValueError("LLM_BASE_URL contains an invalid port.") from exc
        path = url.path.rstrip("/") or "/v1"
        if path.endswith(("/chat/completions", "/models")):
            raise ValueError("Use the API base URL ending in /v1, not a complete request endpoint.")
        self.base_url = urlunsplit((url.scheme, url.netloc, path, "", ""))
        self.api_key = self.api_key or "EMPTY"
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be zero or positive.")
        if not math.isfinite(self.request_timeout) or self.request_timeout <= 0:
            raise ValueError("request_timeout must be finite and positive.")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1].")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be finite and positive.")


def add_llm_arguments(parser: argparse.ArgumentParser) -> None:
    pass
    group = parser.add_argument_group("Qwen server connection")
    group.add_argument("--model", help="Server model ID; overrides LLM_MODEL.")
    group.add_argument("--base_url", "--base-url", dest="base_url", help="API base URL, e.g. http://HOST:8000/v1.")
    group.add_argument("--api_key", "--api-key", dest="api_key", help="Optional server API key; LLM_API_KEY is preferred.")
    group.add_argument("--max_tokens", "--max-tokens", dest="max_tokens", type=int)
    group.add_argument("--max_retries", "--max-retries", dest="max_retries", type=int)
    group.add_argument("--request_timeout", "--timeout", dest="request_timeout", type=float)
    group.add_argument("--top_p", "--top-p", dest="top_p", type=float)
    group.add_argument("--repetition_penalty", "--repetition-penalty", dest="repetition_penalty", type=float)


ConfigT = TypeVar("ConfigT", bound=LLMConfig)


def config_from_args(args: argparse.Namespace, config_type: Type[ConfigT] = LLMConfig) -> ConfigT:
    overrides = {}
    for name in (
        "model", "base_url", "api_key", "max_tokens", "max_retries",
        "request_timeout", "top_p", "repetition_penalty",
    ):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    config = config_type(**overrides)
    config.validate()
    return config
