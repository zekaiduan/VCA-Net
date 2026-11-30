
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from agent_parsing.common import write_json
from llm import LLMClient, LLMConfig


class CachedAgentClient:
    def __init__(self, directory, transport=None):
        self.directory = Path(directory)
        self.transport = transport or LLMClient(LLMConfig())
        self.config = self.transport.config

    def _cache_path(self, user_prompt, temperature, system_prompt, max_tokens):
        settings = asdict(self.config)
        settings.pop("api_key", None)
        
        settings.pop("request_timeout", None); settings.pop("max_retries", None)
        payload = {"settings": settings, "user": user_prompt, "system": system_prompt,
                   "temperature": temperature, "max_tokens_override": max_tokens}
        key = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        return key, self.directory / (key + ".json")

    def chat(self, user_prompt, temperature=.3, *, system_prompt=None, max_tokens=None):
        key, path = self._cache_path(user_prompt, temperature, system_prompt, max_tokens)
        start = time.monotonic()
        if path.exists():
            cached = json.loads(path.read_text())
            if cached.get("key") != key or not isinstance(cached.get("content"), str):
                raise ValueError("Invalid Agent response cache.")
            output, hit = cached["content"], True
        else:
            output = self.transport.chat(user_prompt, temperature, system_prompt=system_prompt, max_tokens=max_tokens)
            write_json(path, {"key": key, "content": output, "created_utc": datetime.now(timezone.utc).isoformat()})
            hit = False
        event = {"utc": datetime.now(timezone.utc).isoformat(), "key": key, "cached": hit,
                 "seconds": round(time.monotonic() - start, 3), "prompt_chars": len(user_prompt),
                 "output_chars": len(output), "temperature": temperature}
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "requests.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(event) + "\n")
        print("AGENT_REQUEST " + json.dumps(event), flush=True)
        return output

    def invalidate_response_cache(self, user_prompt, temperature=.3, *, system_prompt=None,
                                  max_tokens=None, expected_content, reason):
        pass
        key, path = self._cache_path(user_prompt, temperature, system_prompt, max_tokens)
        if not path.exists():
            return
        cached = json.loads(path.read_text())
        if cached.get("key") != key or cached.get("content") != expected_content:
            raise ValueError("Agent response cache changed during format validation.")
        archive = self.directory / "invalid_json"
        archive.mkdir(parents=True, exist_ok=True)
        target = archive / f"{key}.{time.time_ns()}.json"
        path.rename(target)
        event = {"utc": datetime.now(timezone.utc).isoformat(), "key": key,
                 "temperature": temperature, "reason": reason,
                 "archive": str(target.relative_to(self.directory))}
        with (self.directory / "format_retries.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(event) + "\n")

    def close(self):
        self.transport.close()
