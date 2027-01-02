"""High-level pipeline: question -> answer + verified sources."""
from .config import TOP_K, default_rules, default_steps
from .embedder import Embedder
from .graph import BELUM, build_graph
from .ingest import load_index
from .store import HybridRetriever


class Pipeline:
    def __init__(self, out_dir=None, embedder=None, chat_fn=None, steps=None, rules=None):
        chunks, vecs = load_index(out_dir)
        self.embedder = embedder or Embedder()
        self.embedder.expected_dim = int(vecs.shape[1])
        self.retriever = HybridRetriever(chunks, vecs)
        self.steps = {**default_steps(), **(steps or {})}
        self.rules = {**default_rules(), **(rules or {})}
        self.graph = build_graph(self.retriever, self.embedder.embed_one, chat_fn=chat_fn,
                                 steps=self.steps, rules=self.rules)

    def search_only(self, question, k=TOP_K):
        return self.retriever.search(question, self.embedder.embed_one(question), k=k)

    def answer(self, question):
        st = self.graph.invoke({"question": question, "notes": [], "trace": []})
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
            "trace": st.get("trace", []),
            "steps": self.steps,
            "rules": self.rules,
        }
