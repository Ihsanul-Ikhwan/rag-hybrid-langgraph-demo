"""LangGraph 5-step flow: rewrite -> retrieve -> grade -> answer -> verify.

Setiap langkah bisa dinyalakan/dimatikan lewat `steps` (default: semua aktif).
Lima aturan jika-maka (`rules`) mengatur perilaku abstain / fallback.
Semua keputusan dicatat di `trace` (state) untuk log dan ekspor CSV.
"""
import time
from typing import Annotated, Any, Dict, List, TypedDict
import operator

from langgraph.graph import END, START, StateGraph

from .config import MIN_VSIM, TOP_K, default_rules, default_steps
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
    top_vsim: float
    early_abstain: bool
    trace: Annotated[List[Dict[str, Any]], operator.add]


def _ctx(blocks):
    out = []
    for b in blocks:
        out.append(f"[{b['id']}] (dokumen: {b['doc']})\n{b['text']}")
    return "\n\n".join(out)


def _t(step, action, rule=None, ms=None):
    e = {"step": step, "action": action}
    if rule:
        e["rule"] = rule
    if ms is not None:
        e["ms"] = ms
    return e


def build_graph(retriever, embed_fn, chat_fn=None, steps=None, rules=None):
    """retriever: HybridRetriever; embed_fn(text)->vector; chat_fn(messages,...)->text.

    steps: dict 5 sakelar langkah; rules: dict 5 aturan jika-maka.
    """
    chat_fn = chat_fn or chat
    steps = {**default_steps(), **(steps or {})}
    rules = {**default_rules(), **(rules or {})}

    def rewrite(state: RAGState):
        q = state["question"].strip()
        if not steps.get("rewrite", True):
            return {"rewritten": q, "trace": [_t("rewrite", "dimatikan, pakai pertanyaan asli")]}
        t0 = time.perf_counter()
        prompt = (
            "Tulis ulang pertanyaan pengguna berikut agar lebih jelas dan efektif untuk pencarian "
            "dokumen berbahasa Indonesia. Pertahankan maksud aslinya, jangan menambah fakta baru. "
            "Balas HANYA dengan pertanyaan hasil tulis ulang, tanpa penjelasan.\n\n"
            f"Pertanyaan: {q}"
        )
        failed, rw = False, ""
        try:
            rw = chat_fn([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=120)
            rw = (rw or "").strip().splitlines()[0].strip()
        except Exception as exc:
            failed = True
            state.setdefault("notes", []).append(f"rewrite gagal: {exc}")
        ms = round((time.perf_counter() - t0) * 1000)
        if not rw:
            rule = "r5_rewrite_fallback" if rules.get("r5_rewrite_fallback") else None
            return {"rewritten": q, "trace": [_t("rewrite", "kosong/gagal, pakai pertanyaan asli", rule, ms)]}
        if failed:
            return {"rewritten": q, "trace": [_t("rewrite", "gagal, pakai pertanyaan asli", "r5_rewrite_fallback", ms)]}
        return {"rewritten": rw, "trace": [_t("rewrite", "ditulis ulang", None, ms)]}

    def retrieve(state: RAGState):
        if not steps.get("retrieve", True):
            return {"candidates": [], "top_vsim": 0.0, "early_abstain": True,
                    "trace": [_t("retrieve", "dimatikan, tanpa kandidat")]}
        t0 = time.perf_counter()
        q = state.get("rewritten") or state["question"]
        cands = retriever.search(q, embed_fn(q), k=TOP_K)
        top_vsim = max((c.get("vsim", 0.0) for c in cands), default=0.0)
        top_bm25 = max((c.get("bm25", 0.0) for c in cands), default=0.0)
        early = False
        rule = None
        if rules.get("r1_low_score_guard") and (not cands or (top_vsim < MIN_VSIM and top_bm25 <= 0.0)):
            early = True
            rule = "r1_low_score_guard"
        ms = round((time.perf_counter() - t0) * 1000)
        action = f"{len(cands)} kandidat, vsim teratas {top_vsim:.2f}"
        if early:
            action += " -> di bawah ambang, langsung 'belum ditemukan'"
        return {"candidates": cands, "top_vsim": top_vsim, "early_abstain": early,
                "trace": [_t("retrieve", action, rule, ms)]}

    def grade(state: RAGState):
        cands = state.get("candidates", [])
        if state.get("early_abstain"):
            return {"relevant": [], "trace": [_t("grade", "dilewati: r1_low_score_guard aktif")]}
        if not steps.get("grade", True):
            return {"relevant": cands[:3], "trace": [_t("grade", "dimatikan, pakai 3 kandidat teratas")]}
        t0 = time.perf_counter()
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
        ms = round((time.perf_counter() - t0) * 1000)
        if ids is None:
            return {"relevant": cands[:3], "trace": [_t("grade", "gagal/kosong, fallback 3 teratas", None, ms)]}
        rel = [by_id[i] for i in ids if i in by_id]
        if not rel:
            if rules.get("r2_empty_grade_abstain"):
                return {"relevant": [], "trace": [_t("grade", "tidak ada potongan relevan -> abstain",
                                                  "r2_empty_grade_abstain", ms)]}
            return {"relevant": cands[:3], "trace": [_t("grade", "kosong tapi r2 mati, pakai 3 teratas", None, ms)]}
        return {"relevant": rel, "trace": [_t("grade", f"{len(rel)} potongan dinilai relevan", None, ms)]}

    def answer(state: RAGState):
        if not steps.get("answer", True):
            return {"answer": BELUM, "sources": [], "trace": [_t("answer", "dimatikan -> belum ditemukan")]}
        rel = state.get("relevant", [])
        if not rel:
            return {"answer": BELUM, "sources": [], "trace": [_t("answer", "tanpa potongan relevan -> belum ditemukan")]}
        t0 = time.perf_counter()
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
            valid = [by_id[s] for s in src_ids if s in by_id]
            if rules.get("r4_cited_sources_exist"):
                srcs = valid
            else:
                srcs = valid or ([rel[0]] if not src_ids else [])
        else:
            ans, srcs = rel[0]["text"], [rel[0]]
        ms = round((time.perf_counter() - t0) * 1000)
        if BELUM in ans.lower():
            return {"answer": BELUM, "sources": [],
                    "trace": [_t("answer", "model menjawab belum ditemukan", None, ms)]}
        if not srcs:
            if rules.get("r4_cited_sources_exist"):
                return {"answer": BELUM, "sources": [],
                        "trace": [_t("answer", "tidak ada sumber valid di dokumen", "r4_cited_sources_exist", ms)]}
            return {"answer": ans, "sources": [rel[0]], "trace": [_t("answer", "sumber dikosongkan (r4 mati)", None, ms)]}
        return {"answer": ans, "sources": srcs,
                "trace": [_t("answer", "jawaban dibuat", None, ms)]}

    def verify(state: RAGState):
        if state.get("answer") == BELUM:
            return {"verified": True, "trace": [_t("verify", "dilewati: jawaban sudah 'belum ditemukan'")]}
        if not steps.get("verify", True):
            return {"verified": True, "trace": [_t("verify", "dimatikan")]}
        t0 = time.perf_counter()
        rel = state.get("relevant", [])
        srcs = state.get("sources", [])
        if not srcs:
            if rules.get("r3_verify_unsupported"):
                return {"answer": BELUM, "sources": [], "verified": False,
                        "trace": [_t("verify", "tanpa sumber", "r3_verify_unsupported", 0)]}
            return {"verified": True, "trace": [_t("verify", "tanpa sumber tapi r3 mati", None, 0)]}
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
            return {"verified": True, "trace": [_t("verify", "error jaringan, jawaban dipertahankan", None,
                                                   round((time.perf_counter() - t0) * 1000))]}
        ms = round((time.perf_counter() - t0) * 1000)
        if isinstance(obj, dict) and obj.get("supported") is False:
            if rules.get("r3_verify_unsupported"):
                return {"answer": BELUM, "sources": [], "verified": False,
                        "trace": [_t("verify", "tidak didukung -> belum ditemukan", "r3_verify_unsupported", ms)]}
            return {"verified": True, "trace": [_t("verify", "tidak didukung tapi r3 mati", None, ms)]}
        if isinstance(obj, dict) and isinstance(obj.get("sources"), list):
            by_id = {r["id"]: r for r in rel}
            srcs2 = [by_id[s] for s in obj["sources"] if s in by_id]
            if srcs2:
                return {"sources": srcs2, "verified": True,
                        "trace": [_t("verify", "didukung, sumber dipersempit", None, ms)]}
        return {"verified": True, "trace": [_t("verify", "didukung", None, ms)]}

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
