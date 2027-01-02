"""Evaluate the pipeline on data/questions.csv -> out/eval_results.csv + metrics.

Juga menyediakan evaluasi 6 susunan pengaturan (`evaluate_configs`) untuk
membandingkan konfigurasi langkah: rewrite / grade / verify dinyalakan-dimatikankan.
"""
import csv

from .config import OUT_DIR, QUESTIONS_CSV
from .graph import BELUM

# 6 susunan pengaturan: nama -> {langkah: on/off}
CONFIGS = {
    "full_5_langkah":        {"rewrite": True,  "retrieve": True, "grade": True,  "answer": True, "verify": True},
    "tanpa_rewrite":         {"rewrite": False, "retrieve": True, "grade": True,  "answer": True, "verify": True},
    "tanpa_grade":           {"rewrite": True,  "retrieve": True, "grade": False, "answer": True, "verify": True},
    "tanpa_verify":          {"rewrite": True,  "retrieve": True, "grade": True,  "answer": True, "verify": False},
    "tanpa_grade_verify":    {"rewrite": True,  "retrieve": True, "grade": False, "answer": True, "verify": False},
    "tanpa_rewrite_grade_verify": {"rewrite": False, "retrieve": True, "grade": False, "answer": True, "verify": False},
}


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
    by_id_all = {c["id"] for c in pipeline.retriever.chunks}
    for i, q in enumerate(questions, 1):
        res = pipeline.answer(q["question"])
        expected_doc = (q.get("expected_doc") or "").strip()
        answerable = expected_doc.lower() != "none"
        abstain = res["abstain"]
        hit = (expected_doc in res["retrieved_docs"]) if answerable else None
        src_ok = all(s["id"] in by_id_all for s in res["sources"])
        rules_fired = sorted({e["rule"] for e in res.get("trace", []) if e.get("rule")})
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
            "rules_fired": "|".join(rules_fired),
        })
        if verbose:
            print(f"{i:2d}. [{'OK ' if hit or (not answerable and abstain) else 'MISS'}] {q['question'][:70]}")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return _summary(stats, out_csv)


def _summary(stats, out_csv):
    ans = stats["answerable"] or 1
    una = stats["unanswerable"] or 1
    return {
        "total": stats["n"],
        "doc_hit_rate_answerable": round(stats["doc_hit"] / ans, 3),
        "doc_hit": f'{stats["doc_hit"]}/{stats["answerable"]}',
        "abstain_rate_unanswerable": round(stats["abstain_on_unanswerable"] / una, 3),
        "abstain_on_unanswerable": f'{stats["abstain_on_unanswerable"]}/{stats["unanswerable"]}',
        "abstain_on_answerable": f'{stats["abstain_on_answerable"]}/{stats["answerable"]}',
        "all_sources_exist_in_docs": stats["source_valid"] == stats["source_total"],
        "out_csv": str(out_csv),
    }


def evaluate_configs(make_pipeline, questions=None, configs=None, out_csv=None, verbose=True):
    """Jalankan 30 pertanyaan pada 6 susunan pengaturan.

    make_pipeline: callable(steps: dict) -> Pipeline
    Hasil: out/eval_configs.csv (per pertanyaan) + out/eval_configs_summary.csv.
    """
    questions = questions if questions is not None else load_questions()
    configs = configs or CONFIGS
    out_csv = out_csv or (OUT_DIR / "eval_configs.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_rows, all_rows = [], []
    for name, steps in configs.items():
        pipe = make_pipeline(steps)
        per_csv = out_csv.with_name(f"eval_results_{name}.csv")
        s = evaluate(pipe, questions=questions, out_csv=per_csv, verbose=False)
        on = ",".join(k for k, v in steps.items() if v)
        summary_rows.append({"config": name, "langkah_aktif": on, **{k: v for k, v in s.items() if k != "out_csv"},
                             "out_csv": str(per_csv)})
        with open(per_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                all_rows.append({"config": name, **row})
        if verbose:
            print(f"{name:28s} hit {s['doc_hit']:>6s}  abstain-luar {s['abstain_on_unanswerable']:>5s}  "
                  f"abstain-dalam {s['abstain_on_answerable']:>6s}")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    sum_csv = out_csv.with_name("eval_configs_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    return {"out_csv": str(out_csv), "summary_csv": str(sum_csv), "configs": summary_rows}


def answer_with_trace(pipeline, question):
    """Helper: satu pertanyaan + jejak langkah (untuk log)."""
    res = pipeline.answer(question)
    lines = [f"[{e['step']}] {e['action']}" + (f" ({e['rule']})" if e.get("rule") else "")
             for e in res.get("trace", [])]
    return res, "\n".join(lines)
