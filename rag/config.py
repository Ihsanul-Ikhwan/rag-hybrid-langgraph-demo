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


CHUNK_CHARS = int(get("CHUNK_CHARS", "900"))
CHUNK_OVERLAP = int(get("CHUNK_OVERLAP", "150"))
TOP_K = int(get("TOP_K", "8"))
HYBRID_K = int(get("HYBRID_K", "12"))
RRF_K = 60
