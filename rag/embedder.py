"""Embedding providers: Gemini (free tier) with deterministic hash fallback."""
import hashlib
import math
import os
import time

import requests

DEFAULT_GEMINI_EMBED_MODELS = [
    "gemini-embedding-001",
    "text-embedding-004",
    "gemini-embedding-exp-03-07",
]


def _hash_embed(text: str, dim: int = 512):
    vec = [0.0] * dim
    t = " ".join(text.lower().split())
    toks = [t[i:i + 3] for i in range(max(len(t) - 2, 1))]
    for tok in toks:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class Embedder:
    def __init__(self, provider=None, model=None):
        self.provider = (provider or os.environ.get("EMBED_PROVIDER", "gemini")).lower()
        self.model = model or os.environ.get("EMBED_MODEL", "")
        # Dimensi vektor index yang diharapkan (diisi Pipeline). Jika None, tidak dicek.
        self.expected_dim = None

    def _gemini(self, texts):
        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GOOGLE_API_KEY kosong")
        models = [self.model] if self.model else DEFAULT_GEMINI_EMBED_MODELS
        last = None
        for m in models:
            reqs = [
                {"model": f"models/{m}", "content": {"parts": [{"text": t[:8000]}]}}
                for t in texts
            ]
            body = {"requests": reqs}
            for attempt in range(3):
                try:
                    r = requests.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{m}:batchEmbedContents?key={key}",
                        json=body,
                        timeout=90,
                    )
                    if r.status_code != 200:
                        last = f"{m}: HTTP {r.status_code} {r.text[:150]}"
                        if r.status_code in (429, 500, 502, 503, 504):
                            time.sleep(2.0 * (attempt + 1))
                            continue
                        break
                    data = r.json()
                    vecs = [e["values"] for e in data["embeddings"]]
                    if len(vecs) != len(texts):
                        raise RuntimeError("jumlah vektor tidak cocok")
                    self.model = m
                    return vecs
                except Exception as exc:
                    last = f"{m}: {exc}"
                    time.sleep(2.0 * (attempt + 1))
        raise RuntimeError("Gemini embedding gagal: " + str(last))

    def _openai(self, texts):
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY kosong")
        m = self.model or "text-embedding-3-small"
        r = requests.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": m, "input": texts},
            timeout=90,
        )
        r.raise_for_status()
        return [d["embedding"] for d in r.json()["data"]]

    def embed_one(self, text):
        return self.embed([text])[0]

    def embed(self, texts):
        if self.provider == "hash":
            return [_hash_embed(t) for t in texts]
        try:
            if self.provider == "openai":
                return self._openai(texts)
            return self._gemini(texts)
        except Exception as exc:
            strict = os.environ.get("EMBED_STRICT") == "1"
            # Fallback hash hanya aman jika index memang dibuat dengan hash (dim 512).
            # Jika index memakai Gemini (dim lain), fallback akan membuat vektor
            # tidak sebanding -> jangan pernah diam-diam ganti provider.
            if strict or (self.expected_dim is not None and self.expected_dim != 512):
                raise
            print(f"[embedder] fallback ke hash ({exc})")
            self.provider = "hash"
            return [_hash_embed(t) for t in texts]
