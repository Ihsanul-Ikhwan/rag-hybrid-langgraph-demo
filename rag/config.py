import os
import pathlib

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
OUT_DIR = ROOT / "out"
QUESTIONS_CSV = DATA_DIR / "questions.csv"


def get(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def flag(name: str, default: str = "1") -> bool:
    return get(name, default).strip().lower() in ("1", "true", "yes", "on", "ya")


CHUNK_CHARS = int(get("CHUNK_CHARS", "900"))
CHUNK_OVERLAP = int(get("CHUNK_OVERLAP", "150"))
TOP_K = int(get("TOP_K", "8"))
HYBRID_K = int(get("HYBRID_K", "12"))
RRF_K = 60

# ---- Sakelar langkah (bisa dinyalakan/dimatikan per langkah) ----
STEP_DEFAULTS = {
    "rewrite": True,
    "retrieve": True,
    "grade": True,
    "answer": True,
    "verify": True,
}


def default_steps() -> dict:
    """Nilai awal 5 sakelar langkah. Bisa diubah lewat env STEP_<NAMA>=0/1."""
    return {k: flag(f"STEP_{k.upper()}", "1" if v else "0") for k, v in STEP_DEFAULTS.items()}


# ---- 5 aturan jika-maka (semua bisa dimatikan lewat env RULE_<NAMA>=0) ----
RULE_DEFAULTS = {
    "r1_low_score_guard": True,      # JIKA skor kandidat teratas rendah MAKA "belum ditemukan" tanpa panggil LLM
    "r2_empty_grade_abstain": True,  # JIKA grader tidak memilih potongan MAKA "belum ditemukan"
    "r3_verify_unsupported": True,   # JIKA pemeriksa menilai jawaban tak didukung MAKA "belum ditemukan"
    "r4_cited_sources_exist": True,  # JIKA jawaban mengutip id sumber di luar dokumen MAKA buang sumber itu
    "r5_rewrite_fallback": True,     # JIKA tulis ulang gagal/kosong MAKA pakai pertanyaan asli
}


def default_rules() -> dict:
    return {k: flag(f"RULE_{k.upper()}", "1" if v else "0") for k, v in RULE_DEFAULTS.items()}


MIN_VSIM = float(get("MIN_VSIM", "0.30"))   # ambang kesamaan vektor untuk r1_low_score_guard
NO_REWRITE_MIN_CHARS = int(get("NO_REWRITE_MIN_CHARS", "200"))
