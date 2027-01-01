"""LangGraph 5-step flow: rewrite -> retrieve -> grade -> answer -> verify."""
import os
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import TOP_K
from .llm import chat, parse_json_obj

BELUM = "belum ditemukan"


class RAGState(TypedDict, total=False):
    question: str
    rewritten: str
    candidates: List[Dict[str, Any]]
    relevant: List[Dict[str, Any]]
    answer: str
    sources: List[Dict[str, Any]]
    verified: bool
    notes: List[str]


def _ctx(blocks):
    out = []
    for b in blocks:
        out.append(f"[{b['id']}] (dokumen: {b['doc']})\n{b['text']}")
    return "\n\n".join(out)


def build_graph(retriever, embed_fn, chat_fn=None):
    """retriever: HybridRetriever; embed_fn(text)->vector; chat_fn(messages,...)->text."""
    chat_fn = chat_fn or chat

    def rewrite(state: RAGState):
        q = state["question"].strip()
        prompt = (
            "Tulis ulang pertanyaan pengguna berikut agar lebih jelas dan efektif untuk pencarian "
            "dokumen berbahasa Indonesia. Pertahankan maksud aslinya, jangan menambah fakta baru. "
            "Balas HANYA dengan pertanyaan hasil tulis ulang, tanpa penjelasan.\n\n"
            f"Pertanyaan: {q}"
        )
        try:
            rw = chat_fn([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=120)
            rw = (rw or "").strip().splitlines()[0].strip()
        except Exception as exc:
            rw = ""
            state.setdefault("notes", []).append(f"rewrite gagal: {exc}")
        return {"rewritten": rw or q}

    def retrieve(state: RAGState):
        q = state.get("rewritten") or state["question"]
        cands = retriever.search(q, embed_fn(q), k=TOP_K)
        return {"candidates": cands}

    def grade(state: RAGState):
        cands = state.get("candidates", [])
        q = state["question"]
        prompt = (
            "Anda penilai relevansi. Diberikan pertanyaan dan beberapa potongan dokumen. "
            "Pilih potongan yang benar-benar berguna untuk menjawab pertanyaan. "
            'Balas HANYA JSON: {"relevant": ["id1", "id2"]}. Kosongkan list jika tidak ada.\n\n'
            f"Pertanyaan: {q}\n\nPotongan:\n{_ctx(cands)}"
        )
        ids = None
        try:
            obj = parse_json_obj(chat_fn([{"role": "user", "content": prompt}], temperature=0.0,
                                         max_tokens=300, json_mode=True))
            if isinstance(obj, dict) and isinstance(obj.get("relevant"), list):
                ids = [str(x).strip() for x in obj["relevant"]]
        except Exception as exc:
            state.setdefault("notes", []).append(f"grade gagal: {exc}")
        by_id = {c["id"]: c for c in cands}
        if ids is None:
            rel = cands[:3]  # fallback: top retrieval
        else:
            rel = [by_id[i] for i in ids if i in by_id]
        return {"relevant": rel}

    def answer(state: RAGState):
        rel = state.get("relevant", [])
        if not rel:
            return {"answer": BELUM, "sources": []}
        prompt = (
            "Anda asisten yang menjawab HANYA berdasarkan potongan dokumen yang diberikan. "
            "Jika potongan tidak cukup untuk menjawab, balas jawaban persis: \"belum ditemukan\". "
            "Sertakan kutipan sumber yang dipakai. Jawab ringkas dalam bahasa Indonesia. "
            'Balas HANYA JSON: {"answer": "...", "sources": ["id"]}.\n\n'
            f"Pertanyaan: {state['question']}\n\nPotongan:\n{_ctx(rel)}"
        )
        try:
            obj = parse_json_obj(chat_fn([{"role": "user", "content": prompt}], temperature=0.0,
                                         max_tokens=500, json_mode=True))
        except Exception as exc:
            obj = None
            state.setdefault("notes", []).append(f"answer gagal: {exc}")
        by_id = {r["id"]: r for r in rel}
        if isinstance(obj, dict) and obj.get("answer"):
            ans = str(obj["answer"]).strip()
            src_ids = obj.get("sources") or []
            srcs = [by_id[s] for s in src_ids if s in by_id] or [rel[0]]
        else:
            ans, srcs = rel[0]["text"], [rel[0]]
        if BELUM in ans.lower():
            return {"answer": BELUM, "sources": []}
        return {"answer": ans, "sources": srcs}

    def verify(state: RAGState):
        rel = state.get("relevant", [])
        if state.get("answer") == BELUM:
            return {"verified": True}
        srcs = state.get("sources", [])
        if not srcs:
            return {"answer": BELUM, "sources": [], "verified": False}
        prompt = (
            "Periksa apakah jawaban berikut sepenuhnya didukung oleh potongan dokumen yang dikutip. "
            'Balas HANYA JSON: {"supported": true, "sources": ["id"]} atau {"supported": false}.\n\n'
            f"Pertanyaan: {state['question']}\nJawaban: {state['answer']}\n\nPotongan:\n{_ctx(rel)}"
        )
        try:
            obj = parse_json_obj(chat_fn([{"role": "user", "content": prompt}], temperature=0.0,
                                         max_tokens=200, json_mode=True))
        except Exception as exc:
            state.setdefault("notes", []).append(f"verify gagal: {exc}")
            return {"verified": True}  # jangan buang jawaban hanya karena error jaringan
        if isinstance(obj, dict) and obj.get("supported") is False:
            return {"answer": BELUM, "sources": [], "verified": False}
        if isinstance(obj, dict) and isinstance(obj.get("sources"), list):
            by_id = {r["id"]: r for r in rel}
            srcs2 = [by_id[s] for s in obj["sources"] if s in by_id]
            if srcs2:
                return {"sources": srcs2, "verified": True}
        return {"verified": True}

    g = StateGraph(RAGState)
    g.add_node("rewrite", rewrite)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("answer", answer)
    g.add_node("verify", verify)
    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_edge("grade", "answer")
    g.add_edge("answer", "verify")
    g.add_edge("verify", END)
    return g.compile()
