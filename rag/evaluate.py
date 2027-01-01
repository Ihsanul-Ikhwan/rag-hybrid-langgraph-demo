"""Evaluate the pipeline on data/questions.csv -> out/eval_results.csv + metrics."""
import csv
import os

from .config import OUT_DIR, QUESTIONS_CSV
from .graph import BELUM


def load_questions(path=None):
    path = path or QUESTIONS_CSV
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate(pipeline, questions=None, out_csv=None, verbose=True):
    questions = questions if questions is not None else load_questions()
    out_csv = out_csv or (OUT_DIR / "eval_results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows, stats = [], {"n": 0, "answerable": 0, "doc_hit": 0, "abstain_on_answerable": 0,
                       "abstain_on_unanswerable": 0, "unanswerable": 0, "source_valid": 0,
                       "source_total": 0}
    for i, q in enumerate(questions, 1):
        res = pipeline.answer(q["question"])
        expected_doc = (q.get("expected_doc") or "").strip()
        answerable = expected_doc.lower() != "none"
        abstain = res["abstain"]
        hit = (expected_doc in res["retrieved_docs"]) if answerable else None
        # source validity: every cited source id must exist in the index chunks
        by_id = {c["id"] for c in pipeline.retriever.chunks}
        src_ok = all(s["id"] in by_id for s in res["sources"])
        stats["n"] += 1
        stats["source_total"] += 1
        stats["source_valid"] += int(src_ok)
        if answerable:
            stats["answerable"] += 1
            stats["doc_hit"] += int(bool(hit))
            stats["abstain_on_answerable"] += int(abstain)
        else:
            stats["unanswerable"] += 1
            stats["abstain_on_unanswerable"] += int(abstain)
        rows.append({
            "no": i, "question": q["question"], "expected_doc": expected_doc or "none",
            "answerable": answerable, "retrieved_docs": "|".join(res["retrieved_docs"]),
            "doc_hit": hit, "abstain": abstain, "answer": res["answer"],
            "sources": "|".join(s["id"] for s in res["sources"]),
            "reference_answer": q.get("reference_answer", ""), "sources_valid": src_ok,
        })
        if verbose:
            print(f"{i:2d}. [{'OK ' if hit or (not answerable and abstain) else 'MISS'}] {q['question'][:70]}")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ans = stats["answerable"] or 1
    una = stats["unanswerable"] or 1
    summary = {
        "total": stats["n"],
        "doc_hit_rate_answerable": round(stats["doc_hit"] / ans, 3),
        "doc_hit": f'{stats["doc_hit"]}/{stats["answerable"]}',
        "abstain_rate_unanswerable": round(stats["abstain_on_unanswerable"] / una, 3),
        "abstain_on_unanswerable": f'{stats["abstain_on_unanswerable"]}/{stats["unanswerable"]}',
        "abstain_on_answerable": f'{stats["abstain_on_answerable"]}/{stats["answerable"]}',
        "all_sources_exist_in_docs": stats["source_valid"] == stats["source_total"],
        "out_csv": str(out_csv),
    }
    return summary
