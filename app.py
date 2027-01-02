"""Streamlit UI: tanya jawab dokumen + sumber + sakelar langkah + jejak proses."""
import streamlit as st

from rag.config import default_rules, default_steps
from rag.pipeline import Pipeline

st.set_page_config(page_title="Chatbot RAG Dokumen", page_icon="📚", layout="centered")


@st.cache_resource
def get_pipeline(steps_key, rules_key):
    return Pipeline(steps=dict(steps_key), rules=dict(rules_key))


st.title("📚 Chatbot Tanya Jawab Dokumen")
st.caption("Jawaban hanya dari dokumen. Jika tidak ada sumber yang mendukung → \"belum ditemukan\".")

STEP_LABELS = {
    "rewrite": "1. Tulis ulang pertanyaan",
    "retrieve": "2. Cari (hybrid vektor + BM25)",
    "grade": "3. Nilai relevansi",
    "answer": "4. Jawab",
    "verify": "5. Periksa jawaban",
}
RULE_LABELS = {
    "r1_low_score_guard": "Jika skor rendah → \"belum ditemukan\"",
    "r2_empty_grade_abstain": "Jika tidak ada yang relevan → \"belum ditemukan\"",
    "r3_verify_unsupported": "Jika jawaban tak didukung → \"belum ditemukan\"",
    "r4_cited_sources_exist": "Jika sumber tak ada di dokumen → buang",
    "r5_rewrite_fallback": "Jika tulis ulang gagal → pakai pertanyaan asli",
}

with st.sidebar:
    st.subheader("Langkah (nyalakan/matikan)")
    _steps = default_steps()
    steps = {k: st.checkbox(STEP_LABELS[k], value=_steps[k], key=f"step_{k}") for k in _steps}
    st.subheader("Aturan jika-maka")
    _rules = default_rules()
    rules = {k: st.checkbox(RULE_LABELS[k], value=_rules[k], key=f"rule_{k}") for k in _rules}

steps_key = tuple(sorted(steps.items()))
rules_key = tuple(sorted(rules.items()))
pipe = get_pipeline(steps_key, rules_key)

q = st.text_input("Pertanyaan", placeholder="Contoh: Berapa batas SKS per semester?")
if st.button("Tanya", type="primary") and q.strip():
    with st.spinner("Mencari di dokumen..."):
        res = pipe.answer(q.strip())
    if res["abstain"]:
        st.warning("**belum ditemukan** — tidak ada sumber dokumen yang mendukung jawaban.")
    else:
        st.success(res["answer"])
        st.markdown("**Sumber:**")
        for s in res["sources"]:
            with st.expander(f"📄 {s['doc']} · {s['id']}"):
                st.write(s["text"])
    with st.expander("ℹ️ Detail retrieval"):
        st.write("Pertanyaan ditulis ulang:", res["rewritten"])
        st.write("Dokumen kandidat:", ", ".join(res["retrieved_docs"]))
    with st.expander("🧭 Jejak langkah (log)"):
        for e in res.get("trace", []):
            st.write(f"**{e['step']}** — {e['action']}"
                     + (f"  · aturan: `{e['rule']}`" if e.get("rule") else ""))
