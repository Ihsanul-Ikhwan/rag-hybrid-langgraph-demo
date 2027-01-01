"""CLI: build index lalu jalankan evaluasi 30 pertanyaan."""
import json
import sys

sys.path.insert(0, ".")

from rag.ingest import build_index  # noqa: E402


def main():
    if "--no-build" not in sys.argv:
        print("Membangun index:", build_index())
    from rag.evaluate import evaluate  # noqa: E402
    from rag.pipeline import Pipeline  # noqa: E402

    summary = evaluate(Pipeline())
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
