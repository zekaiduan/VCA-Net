






from __future__ import annotations

import argparse
import sys

from llm import LLMClient, add_llm_arguments, config_from_args


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 Qwen2.5-32B-Instruct-AWQ 服务接口")
    add_llm_arguments(parser)
    parser.add_argument("--list-models", action="store_true", help="仅列出服务器实际提供的模型 ID")
    parser.add_argument("--prompt", default="Reply with only the number: what is 4 + 4?")
    args = parser.parse_args()
    try:
        config = config_from_args(args)
        print(f"API base: {config.base_url}")
        print(f"Requested model: {config.model}")
        with LLMClient(config) as client:
            if args.list_models:
                for model_id in client.list_models():
                    print(model_id)
                return 0
            response = client.chat(
                args.prompt, temperature=0.0,
                system_prompt="You are a helpful assistant. Follow the user's output format exactly.",
                max_tokens=min(config.max_tokens, 128),
            )
            print("Response:", response)
        return 0
    except Exception as exc:
        print(f"接口检查失败 ({type(exc).__name__}): {exc}", file=sys.stderr)
        print(
            "请检查 LLM_BASE_URL、/v1/models 返回的模型 ID、服务认证和上下文长度限制。",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
