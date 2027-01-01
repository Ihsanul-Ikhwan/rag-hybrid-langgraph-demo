"""Streamlit UI: tanya jawab dokumen + sumber."""
import streamlit as st

from rag.pipeline import Pipeline

st.set_page_config(page_title="Chatbot RAG Dokumen", page_icon="📚", layout="centered")


@st.cache_resource
def get_pipeline():
    return Pipeline()


st.title("📚 Chatbot Tanya Jawab Dokumen")
st.caption("Jawaban hanya dari dokumen. Jika tidak ada sumber yang mendukung → \"belum ditemukan\".")

pipe = get_pipeline()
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
