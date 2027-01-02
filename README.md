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

## Sakelar langkah, aturan jika-maka, dan jejak log

Tiap langkah bisa dinyalakan/dimatikan dari sidebar Streamlit, dari kode (`Pipeline(steps={...})`), atau dari `.env` (`STEP_REWRITE=0`, `STEP_GRADE=0`, `STEP_VERIFY=0`, dst.).

| Langkah | Kalau dimatikan |
|---|---|
| `rewrite` | pakai pertanyaan asli apa adanya |
| `retrieve` | tanpa kandidat → "belum ditemukan" |
| `grade` | pakai 3 kandidat teratas hasil retrieval |
| `answer` | langsung "belum ditemukan" |
| `verify` | jawaban dipakai tanpa diperiksa ulang |

Lima aturan jika-maka (semua bisa dimatikan lewat `RULE_<NAMA>=0`):

| Aturan | Jika → maka |
|---|---|
| `r1_low_score_guard` | skor kandidat teratas di bawah `MIN_VSIM` (default 0,30) dan BM25 nol → "belum ditemukan" tanpa memanggil LLM |
| `r2_empty_grade_abstain` | penilai relevansi tidak memilih potongan → "belum ditemukan" (kalau dimatikan: pakai 3 kandidat teratas) |
| `r3_verify_unsupported` | pemeriksa jawaban menilai tidak didukung → "belum ditemukan" |
| `r4_cited_sources_exist` | jawaban mengutip id sumber yang tidak ada di dokumen → sumber dibuang; kalau habis → "belum ditemukan" |
| `r5_rewrite_fallback` | tulis ulang gagal/kosong → pakai pertanyaan asli |

Setiap keputusan tiap langkah dicatat di `trace` (ditampilkan di expander "Jejak langkah" pada UI, dan kolom `rules_fired` di CSV evaluasi), sehingga alasan sebuah pertanyaan dijawab "belum ditemukan" bisa dilacak.

## Evaluasi 6 susunan pengaturan

```bash
python scripts/evaluate.py --configs        # 30 pertanyaan × 6 konfigurasi
python scripts/evaluate.py --configs --limit 5   # uji cepat
```

Menghasilkan `out/eval_configs.csv` (semua jawaban per konfigurasi), `out/eval_results_<config>.csv` per konfigurasi, dan `out/eval_configs_summary.csv` (tabel ringkas: dokumen tepat, abstain di luar dokumen, abstain di dalam dokumen, sumber valid).

| Konfigurasi | rewrite | grade | verify |
|---|---|---|---|
| `full_5_langkah` | ✅ | ✅ | ✅ |
| `tanpa_rewrite` | — | ✅ | ✅ |
| `tanpa_grade` | ✅ | — | ✅ |
| `tanpa_verify` | ✅ | ✅ | — |
| `tanpa_grade_verify` | ✅ | — | — |
| `tanpa_rewrite_grade_verify` | — | — | — |

<!-- EVAL_CONFIG_RESULTS -->

## Konfigurasi (`.env`)

| Variabel | Nilai | Keterangan |
|---|---|---|
| `LLM_PROVIDER` | `gemini` / `deepseek` / `openai` | default `gemini` |
| `LLM_MODEL` | mis. `gemini-3.5-flash-lite`, `deepseek-chat` | |
| `GOOGLE_API_KEY` / `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` | — | salah satu sesuai provider |
| `EMBED_PROVIDER` | `gemini` / `openai` / `hash` | `hash` = offline (hanya untuk tes) |
| `EMBED_MODEL` | default `gemini-embedding-001` | |
| `TOP_K`, `HYBRID_K`, `CHUNK_CHARS`, `CHUNK_OVERLAP` | 8, 12, 900, 150 | |
| `STEP_REWRITE`, `STEP_GRADE`, `STEP_VERIFY` | `1`/`0` | sakelar langkah awal (bisa diubah di sidebar UI) |
| `RULE_R1_LOW_SCORE_GUARD` … `RULE_R5_REWRITE_FALLBACK` | `1`/`0` | sakelar 5 aturan jika-maka |
| `MIN_VSIM` | `0.30` | ambang skor untuk aturan `r1_low_score_guard` |

## Catatan untuk versi produksi

- Ganti index vektor numpy dengan **Chroma/Qdrant/FAISS** — hanya `rag/store.py` yang perlu disentuh.
- Tambah kolom metadata (halaman/nomor sumber) di `ingest.py` bila dokumen berupa PDF per halaman.
- Naikkan `TOP_K`/`HYBRID_K` atau tambah reranker kalau korpus besar.
- Jangan commit `.env` atau `out/`.

## Lisensi

MIT — lihat `LICENSE`.
