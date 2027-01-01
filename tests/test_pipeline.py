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


if __name__ == "__main__":
    unittest.main(verbosity=2)
