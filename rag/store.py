"""Hybrid retriever: dense vectors (cosine) + BM25, fused with RRF."""
import re
from collections import Counter

import numpy as np
from rank_bm25 import BM25Okapi

from .config import HYBRID_K, RRF_K

STOPWORDS = set(
    "yang dan di ke dari untuk pada dengan adalah atau ini itu sebagai dalam akan oleh juga "
    "tidak ada bisa dapat harus agar jika maka tentang serta para kami kita saya anda mereka "
    "apa apakah berapa bagaimana kapan siapa mana mengapa kenapa saja sudah belum telah".split()
)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize_id(text: str):
    return [t for t in (w.lower() for w in _TOKEN_RE.findall(text)) if t not in STOPWORDS and len(t) > 1]


class HybridRetriever:
    def __init__(self, chunks, embeddings):
        """chunks: list of dict(id, doc, idx, text). embeddings: np.ndarray [n, d]."""
        self.chunks = chunks
        mats = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(mats, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = mats / norms
        self.bm25 = BM25Okapi([tokenize_id(c["text"]) for c in chunks])

    def _vector_scores(self, qvec):
        v = np.asarray(qvec, dtype=np.float32).reshape(-1)
        if v.shape[0] != self.matrix.shape[1]:
            raise ValueError(
                f"dimensi vektor query {v.shape[0]} != dimensi index {self.matrix.shape[1]} "
                "(provider embedding tidak konsisten dengan saat index dibuat)"
            )
        n = np.linalg.norm(v) or 1.0
        return self.matrix @ (v / n)

    def search(self, query, qvec, k=8, k_each=None):
        k_each = k_each or HYBRID_K
        n = len(self.chunks)
        k_each = min(k_each, n)
        # dense ranking
        vscores = self._vector_scores(qvec)
        vtop = np.argsort(-vscores)[:k_each]
        # bm25 ranking
        bm = self.bm25.get_scores(tokenize_id(query))
        btop = np.argsort(-bm)[:k_each]
        fused = {}
        for rank, i in enumerate(vtop):
            fused.setdefault(int(i), {"score": 0.0, "vrank": None, "brank": None})
            fused[int(i)]["score"] += 1.0 / (RRF_K + rank + 1)
            fused[int(i)]["vrank"] = rank + 1
        for rank, i in enumerate(btop):
            fused.setdefault(int(i), {"score": 0.0, "vrank": None, "brank": None})
            fused[int(i)]["score"] += 1.0 / (RRF_K + rank + 1)
            fused[int(i)]["brank"] = rank + 1
        order = sorted(fused.items(), key=lambda kv: -kv[1]["score"])[:k]
        out = []
        for i, meta in order:
            c = dict(self.chunks[i])
            c.update(score=round(meta["score"], 5), vrank=meta["vrank"], brank=meta["brank"],
                     vsim=round(float(vscores[i]), 4), bm25=round(float(bm[i]), 3))
            out.append(c)
        return out


def rrf_merge(rankings, k=60):
    """Utility: merge several ranked id-lists (kept for tests/experiments)."""
    scores = Counter()
    for r in rankings:
        for rank, item in enumerate(r):
            scores[item] += 1.0 / (k + rank + 1)
    return [item for item, _ in scores.most_common()]
