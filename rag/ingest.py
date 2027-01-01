"""Ingest documents -> chunks -> embeddings -> saved index (out/)."""
import json
import re

import numpy as np

from .config import CHUNK_CHARS, CHUNK_OVERLAP, DOCS_DIR, OUT_DIR
from .embedder import Embedder


def split_text(text: str, chunk_chars=None, overlap=None):
    chunk_chars = chunk_chars or CHUNK_CHARS
    overlap = overlap if overlap is not None else CHUNK_OVERLAP
    text = re.sub(r"[ \t]+", " ", text).strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces = []
    for p in paras:
        if len(p) <= chunk_chars:
            pieces.append(p)
        else:
            sents = re.split(r"(?<=[.!?])\s+", p)
            buf = ""
            for s in sents:
                if len(buf) + len(s) + 1 > chunk_chars and buf:
                    pieces.append(buf.strip())
                    buf = buf[-overlap:] if overlap else ""
                buf = (buf + " " + s).strip()
            if buf.strip():
                pieces.append(buf.strip())
    # merge short adjacent pieces
    chunks, buf = [], ""
    for p in pieces:
        if len(buf) + len(p) + 2 <= chunk_chars:
            buf = (buf + "\n\n" + p).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = p[-overlap:] + "\n\n" + p if overlap and len(p) > overlap else p
    if buf:
        chunks.append(buf)
    return chunks


def load_docs(docs_dir=None):
    docs_dir = docs_dir or DOCS_DIR
    files = sorted(p for p in docs_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"Tidak ada .txt di {docs_dir}")
    return [(p.stem, p.read_text(encoding="utf-8", errors="ignore")) for p in files]


def build_index(docs_dir=None, out_dir=None, embedder=None):
    docs_dir = docs_dir or DOCS_DIR
    out_dir = out_dir or OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    embedder = embedder or Embedder()
    chunks = []
    for doc_id, text in load_docs(docs_dir):
        for i, c in enumerate(split_text(text)):
            chunks.append({"id": f"{doc_id}#{i}", "doc": doc_id, "idx": i, "text": c})
    vecs = embedder.embed([c["text"] for c in chunks])
    np.save(out_dir / "embeddings.npy", np.asarray(vecs, dtype=np.float32))
    (out_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "index_meta.json").write_text(
        json.dumps({"embed_provider": embedder.provider, "embed_model": embedder.model,
                    "n_chunks": len(chunks), "n_docs": len({c["doc"] for c in chunks})}, indent=1),
        encoding="utf-8",
    )
    return {"n_chunks": len(chunks), "n_docs": len({c["doc"] for c in chunks})}


def load_index(out_dir=None):
    out_dir = out_dir or OUT_DIR
    chunks = json.loads((out_dir / "chunks.json").read_text(encoding="utf-8"))
    vecs = np.load(out_dir / "embeddings.npy")
    return chunks, vecs


if __name__ == "__main__":
    print(build_index())
