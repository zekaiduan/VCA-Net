





from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

from .config import LLMConfig


class LLMResponseError(RuntimeError):
    pass


class LLMClient:
    pass





    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        *,
        system_prompt: Optional[str] = None,
        sdk_client: Optional[Any] = None,
    ):
        self.config = config or LLMConfig()
        self.config.validate()
        self.system_prompt = system_prompt
        if sdk_client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "缺少 openai 客户端依赖，请运行 python -m pip install -r requirements.txt"
                ) from exc
            sdk_client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.request_timeout,
                max_retries=self.config.max_retries,
            )
        self._client = sdk_client

    def chat(
        self,
        user_prompt: str,
        temperature: float = 0.3,
        *,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        pass
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must contain text.")
        instructions = self.system_prompt if system_prompt is None else system_prompt
        messages = []
        if instructions:
            messages.append({"role": "system", "content": instructions})
        messages.append({"role": "user", "content": user_prompt})
        return self.complete(messages, temperature=temperature, max_tokens=max_tokens)

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: Optional[int] = None,
    ) -> str:
        pass




        if not messages:
            raise ValueError("messages must not be empty.")
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be in [0, 2].")
        token_limit = self.config.max_tokens if max_tokens is None else max_tokens
        if token_limit <= 0:
            raise ValueError("max_tokens must be positive.")
        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=[dict(message) for message in messages],
            temperature=temperature,
            top_p=self.config.top_p,
            max_tokens=token_limit,
            extra_body={"repetition_penalty": self.config.repetition_penalty},
        )
        if not response.choices:
            raise LLMResponseError("Qwen server returned no choices.")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise LLMResponseError(
                "Qwen output was truncated (finish_reason=length). "
                "Increase --max_tokens within the server context limit or shorten/chunk the input."
            )
        if choice.finish_reason == "content_filter" or getattr(choice.message, "refusal", None):
            raise LLMResponseError("Qwen server did not provide a usable text response.")
        content = choice.message.content
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("Qwen server returned empty text; check model ID and generation settings.")
        return content

    def list_models(self) -> list[str]:
        pass
        return [model.id for model in self._client.models.list().data]

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
