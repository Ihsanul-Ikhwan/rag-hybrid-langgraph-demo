"""Minimal OpenAI-compatible LLM client (Gemini free tier, DeepSeek, OpenAI)."""
import json
import os
import re
import time

import requests


class LLMError(RuntimeError):
    pass


def provider_config():
    p = os.environ.get("LLM_PROVIDER", "gemini").lower()
    if p == "deepseek":
        return "https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",), os.environ.get("LLM_MODEL", "deepseek-chat")
    if p == "openai":
        return "https://api.openai.com/v1", ("OPENAI_API_KEY",), os.environ.get("LLM_MODEL", "gpt-4o-mini")
    return (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite"),
    )


def _key(names):
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    raise LLMError("API key tidak ditemukan: " + "/".join(names))


def chat(messages, temperature=0.0, max_tokens=900, json_mode=False, timeout=90):
    """Return assistant text. Raises LLMError on failure."""
    base, key_names, model = provider_config()
    key = _key(key_names)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    last = None
    for attempt in range(3):
        try:
            r = requests.post(
                base.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            if r.status_code >= 400:
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                time.sleep(1.5 * (attempt + 1))
                continue
            data = r.json()
            return (data["choices"][0]["message"].get("content") or "").strip()
        except Exception as exc:  # network / parse
            last = str(exc)
            time.sleep(1.5 * (attempt + 1))
    raise LLMError(str(last))


def parse_json_obj(text):
    """Best-effort parse of a JSON object from LLM text."""
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None
