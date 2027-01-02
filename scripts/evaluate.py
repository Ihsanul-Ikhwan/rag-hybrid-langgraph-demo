"""CLI: build index lalu jalankan evaluasi 30 pertanyaan.

  python scripts/evaluate.py                # 1 konfigurasi (default semua langkah aktif)
  python scripts/evaluate.py --configs      # 6 susunan pengaturan (rewrite/grade/verify on-off)
  python scripts/evaluate.py --limit 10     # hanya 10 pertanyaan pertama
"""
import json
import sys

sys.path.insert(0, ".")


def main():
    args = sys.argv[1:]
    limit = None
    if "--limit" in args:
        limit = int(args[args.index("--limit") + 1])
    if "--no-build" not in args:
        from rag.ingest import build_index  # noqa: E402

        print("Membangun index:", build_index())
    from rag.evaluate import evaluate, evaluate_configs, load_questions  # noqa: E402
    from rag.pipeline import Pipeline  # noqa: E402

    questions = load_questions()
    if limit:
        questions = questions[:limit]

    if "--configs" in args:
        out = evaluate_configs(lambda steps: Pipeline(steps=steps), questions=questions)
        print(json.dumps({"summary_csv": out["summary_csv"], "configs": out["configs"]},
                         indent=2, ensure_ascii=False))
    else:
        summary = evaluate(Pipeline(), questions=questions)
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
