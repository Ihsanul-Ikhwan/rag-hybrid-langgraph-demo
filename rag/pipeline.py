"""High-level pipeline: question -> answer + verified sources."""
import os

from .config import TOP_K
from .embedder import Embedder
from .graph import BELUM, build_graph
from .ingest import load_index
from .store import HybridRetriever


class Pipeline:
    def __init__(self, out_dir=None, embedder=None, chat_fn=None):
        chunks, vecs = load_index(out_dir)
        self.embedder = embedder or Embedder()
        self.retriever = HybridRetriever(chunks, vecs)
        self.graph = build_graph(self.retriever, self.embedder.embed_one, chat_fn=chat_fn)

    def search_only(self, question, k=TOP_K):
        return self.retriever.search(question, self.embedder.embed_one(question), k=k)

    def answer(self, question):
        st = self.graph.invoke({"question": question, "notes": []})
        srcs = [
            {"id": s["id"], "doc": s["doc"], "text": s["text"][:600]} for s in st.get("sources", [])
        ]
        return {
            "question": question,
            "rewritten": st.get("rewritten", ""),
            "answer": st.get("answer", BELUM),
            "sources": srcs,
            "abstain": st.get("answer", BELUM) == BELUM,
            "retrieved_docs": sorted({c["doc"] for c in st.get("candidates", [])}),
        }
