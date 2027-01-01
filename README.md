# RAG Hybrid + LangGraph (Demo)

Prototipe chatbot tanya-jawab dokumen berbahasa Indonesia: **hybrid retrieval (vektor + BM25, fusi RRF)**, alur **LangGraph 5 langkah** (tulis ulang pertanyaan → cari → nilai relevansi → jawab → periksa jawaban), UI **Streamlit** 1 halaman, dan **skrip evaluasi** yang menjalankan daftar pertanyaan lalu menyimpan hasilnya ke CSV.

> Dibuat sebagai demo publik (data sintetis tentang universitas fiktif). Untuk data klien yang rahasia: jangan pernah commit dokumen/API key ke repo.

## Hasil evaluasi (benchmark 30 pertanyaan, 25 terjawab + 5 di luar dokumen)

| Metrik | Hasil |
|---|---|
| Dokumen benar ditemukan di top-k | **25/25 (100%)** |
| Pertanyaan di luar dokumen dijawab "belum ditemukan" | **5/5 (100%)** |
| Pertanyaan terjawab dijawab (tidak abstain) | 24/25 |
| Semua sumber yang ditampilkan ada di dokumen | ✅ ya |

Konfigurasi tes: LLM `gemini-3.5-flash-lite`, embedding `gemini-embedding-001`, `TOP_K=8`, `HYBRID_K=12`, `RRF_K=60`. Hasil mentah ada di `out/eval_results.csv` (dibuat ulang tiap evaluasi). Tes unit offline (tanpa API key): `tests/test_pipeline.py`.

## Arsitektur

```
dokumen .txt ──► ingest.py ──► chunking (≈900 karakter, overlap 150)
                                 ├──► embedding ──► matriks vektor (cosine)   ┐
                                 └──► tokenisasi ID ──► BM25 (rank-bm25)     ├─► HybridRetriever
                                                                               │   (RRF fusion, k=60)
pertanyaan ──► LangGraph: rewrite → retrieve → grade → answer → verify ───────┘
                                  │         │        │        └─ "belum ditemukan" bila tidak didukung
                                  └─ 5 node, state tunggal (RAGState)
```

- `rag/graph.py` — 5 node LangGraph (`StateGraph`), output JSON terstruktur untuk grade/answer/verify; abstain dua lapis: grader mengosongkan kandidat → "belum ditemukan"; verifier menolak jawaban tanpa dukungan → "belum ditemukan".
- `rag/llm.py` — klien OpenAI-compatible (Gemini free tier / DeepSeek / OpenAI) via `requests`, retry 3×, parser JSON toleran.
- `rag/embedder.py` — embedding Gemini (`gemini-embedding-001`, 3.072 dim) dengan fallback `hash` offline untuk tes/tanpa jaringan.
- `rag/store.py` — `HybridRetriever`: cosine vektor + BM25 + Reciprocal Rank Fusion. Index vektor diisolasi di sini supaya mudah diganti Chroma/FAISS/Qdrant.
- `rag/ingest.py`, `rag/evaluate.py`, `rag/pipeline.py`, `app.py` (Streamlit), `scripts/evaluate.py`.

## Cara menjalankan

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env            # isi GOOGLE_API_KEY (atau LLM_PROVIDER=deepseek/openai)
```

Taruh dokumen `.txt` di `data/docs/`, pertanyaan di `data/questions.csv` (kolom: `question,expected_doc,reference_answer`; `expected_doc=none` untuk pertanyaan di luar dokumen).

```bash
# 1) bangun index + evaluasi 30 pertanyaan → out/eval_results.csv
python scripts/evaluate.py

# 2) UI
streamlit run app.py

# 3) tes unit offline (tanpa API key)
EMBED_PROVIDER=hash python tests/test_pipeline.py
```

## Konfigurasi (`.env`)

| Variabel | Nilai | Keterangan |
|---|---|---|
| `LLM_PROVIDER` | `gemini` / `deepseek` / `openai` | default `gemini` |
| `LLM_MODEL` | mis. `gemini-3.5-flash-lite`, `deepseek-chat` | |
| `GOOGLE_API_KEY` / `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` | — | salah satu sesuai provider |
| `EMBED_PROVIDER` | `gemini` / `openai` / `hash` | `hash` = offline (hanya untuk tes) |
| `EMBED_MODEL` | default `gemini-embedding-001` | |
| `TOP_K`, `HYBRID_K`, `CHUNK_CHARS`, `CHUNK_OVERLAP` | 8, 12, 900, 150 | |

## Catatan untuk versi produksi

- Ganti index vektor numpy dengan **Chroma/Qdrant/FAISS** — hanya `rag/store.py` yang perlu disentuh.
- Tambah kolom metadata (halaman/nomor sumber) di `ingest.py` bila dokumen berupa PDF per halaman.
- Naikkan `TOP_K`/`HYBRID_K` atau tambah reranker kalau korpus besar.
- Jangan commit `.env` atau `out/`.

## Lisensi

MIT — lihat `LICENSE`.
