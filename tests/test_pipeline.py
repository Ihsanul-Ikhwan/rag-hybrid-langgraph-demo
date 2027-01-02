"""Tes offline: retrieval hybrid + alur LangGraph 5 langkah dengan LLM palsu."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["EMBED_PROVIDER"] = "hash"

from rag.embedder import Embedder  # noqa: E402
from rag.graph import build_graph, BELUM  # noqa: E402
from rag.ingest import build_index  # noqa: E402
from rag.pipeline import Pipeline  # noqa: E402
from rag.store import HybridRetriever, tokenize_id  # noqa: E402


def fake_chat(messages, **kw):
    """LLM palsu: jawab berdasar potongan yang dikasih di prompt."""
    prompt = messages[-1]["content"]
    if "Tulis ulang pertanyaan" in prompt:
        return "Berapa batas SKS untuk IPK 3,10?"
    if "Anda penilai relevansi" in prompt:
        ids = []
        for line in prompt.splitlines():
            if line.startswith("[") and "]" in line:
                ids.append(line[1:line.index("]")])
        return '{"relevant": %s}' % str(ids[:2]).replace("'", '"')
    if "Anda asisten yang menjawab" in prompt:
        if "tidak ada" in prompt.lower() and False:
            return '{"answer": "belum ditemukan", "sources": []}'
        first = [l for l in prompt.splitlines() if l.startswith("[")][0]
        return '{"answer": "24 SKS", "sources": ["%s"]}' % first[1:first.index("]")]
    if "Periksa apakah jawaban" in prompt:
        return '{"supported": true}'
    return ""


def fake_chat_abstain(messages, **kw):
    if "Anda penilai relevansi" in messages[-1]["content"]:
        return '{"relevant": []}'
    return fake_chat(messages, **kw)


class TestRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.info = build_index(out_dir=__import__("pathlib").Path(cls.tmp), embedder=Embedder("hash"))

    def test_index_and_chunks(self):
        self.assertEqual(self.info["n_docs"], 8)
        self.assertGreaterEqual(self.info["n_chunks"], 8)

    def test_tokenizer(self):
        self.assertEqual(tokenize_id("Berapa SKS per semester?"), ["sks", "per", "semester"])
        self.assertNotIn("dan", tokenize_id("dan yang di"))

    def test_hybrid_retrieval_finds_doc(self):
        p = Pipeline(out_dir=__import__("pathlib").Path(self.tmp), embedder=Embedder("hash"), chat_fn=fake_chat)
        hits = p.search_only("Berapa SKS maksimal jika IPK 3,10?")
        self.assertTrue(hits)
        self.assertIn("doc03_peraturan_akademik", [h["doc"] for h in hits[:3]])

    def test_graph_answer_and_sources(self):
        p = Pipeline(out_dir=__import__("pathlib").Path(self.tmp), embedder=Embedder("hash"), chat_fn=fake_chat)
        res = p.answer("Berapa SKS maksimal jika IPK 3,10?")
        self.assertEqual(res["answer"], "24 SKS")
        self.assertEqual(res["abstain"], False)
        self.assertTrue(res["sources"])
        chunk_ids = {c["id"] for c in p.retriever.chunks}
        for s in res["sources"]:
            self.assertIn(s["id"], chunk_ids)

    def test_abstain_when_no_relevant(self):
        p = Pipeline(out_dir=__import__("pathlib").Path(self.tmp), embedder=Embedder("hash"),
                     chat_fn=fake_chat_abstain)
        res = p.answer("Berapa harga tiket kereta ke Jakarta?")
        self.assertEqual(res["answer"], BELUM)
        self.assertEqual(res["sources"], [])


def fake_chat_verify_false(messages, **kw):
    if "Periksa apakah jawaban" in messages[-1]["content"]:
        return '{"supported": false}'
    return fake_chat(messages, **kw)


class TestTogglesAndRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        build_index(out_dir=__import__("pathlib").Path(cls.tmp), embedder=Embedder("hash"))

    def _p(self, chat_fn=fake_chat, **kw):
        return Pipeline(out_dir=__import__("pathlib").Path(self.tmp), embedder=Embedder("hash"),
                        chat_fn=chat_fn, **kw)

    def test_rewrite_off_uses_original_question(self):
        p = self._p(steps={"rewrite": False}, rules={"r1_low_score_guard": False})
        res = p.answer("Berapa SKS maksimal jika IPK 3,10?")
        self.assertEqual(res["rewritten"], "Berapa SKS maksimal jika IPK 3,10?")
        self.assertTrue(any(e["step"] == "rewrite" and "dimatikan" in e["action"] for e in res["trace"]))

    def test_verify_off_keeps_unsupported_answer(self):
        on = self._p(chat_fn=fake_chat_verify_false, rules={"r1_low_score_guard": False})
        self.assertEqual(on.answer("Berapa SKS maksimal jika IPK 3,10?")["answer"], BELUM)
        off = self._p(chat_fn=fake_chat_verify_false, steps={"verify": False},
                      rules={"r1_low_score_guard": False})
        self.assertEqual(off.answer("Berapa SKS maksimal jika IPK 3,10?")["answer"], "24 SKS")

    def test_grade_off_and_empty_grade_rule(self):
        p_abstain = self._p(chat_fn=fake_chat_abstain, rules={"r1_low_score_guard": False})
        self.assertEqual(p_abstain.answer("Berapa SKS maksimal jika IPK 3,10?")["answer"], BELUM)
        p_no_rule = self._p(chat_fn=fake_chat_abstain,
                            rules={"r1_low_score_guard": False, "r2_empty_grade_abstain": False})
        res = p_no_rule.answer("Berapa SKS maksimal jika IPK 3,10?")
        self.assertEqual(res["answer"], "24 SKS")
        p_grade_off = self._p(steps={"grade": False}, rules={"r1_low_score_guard": False})
        self.assertEqual(p_grade_off.answer("Berapa SKS maksimal jika IPK 3,10?")["answer"], "24 SKS")

    def test_trace_has_five_steps(self):
        p = self._p(rules={"r1_low_score_guard": False})
        res = p.answer("Berapa SKS maksimal jika IPK 3,10?")
        self.assertEqual([e["step"] for e in res["trace"]],
                         ["rewrite", "retrieve", "grade", "answer", "verify"])

    def test_evaluate_configs_writes_csv(self):
        from rag.evaluate import evaluate_configs
        qs = [{"question": "Berapa SKS maksimal jika IPK 3,10?", "expected_doc": "doc03_peraturan_akademik",
               "reference_answer": "24 SKS"},
              {"question": "Berapa harga tiket kereta ke Jakarta?", "expected_doc": "none", "reference_answer": ""}]
        out = evaluate_configs(lambda steps: self._p(steps=steps), questions=qs,
                               configs={"full": {"rewrite": True, "retrieve": True, "grade": True,
                                                 "answer": True, "verify": True},
                                        "tanpa_verify": {"rewrite": True, "retrieve": True, "grade": True,
                                                         "answer": True, "verify": False}},
                               out_csv=__import__("pathlib").Path(self.tmp) / "eval_configs.csv",
                               verbose=False)
        self.assertEqual(len(out["configs"]), 2)
        self.assertTrue(__import__("pathlib").Path(out["summary_csv"]).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
