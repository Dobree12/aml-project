import tempfile
import unittest
from pathlib import Path

from mosaic.contracts import ClinicalAssessment, Evidence, Recommendation
from mosaic.rag import build_retriever, load_corpus
from mosaic.rag.bm25 import BM25Retriever, tokenize
from mosaic.rag.corpus import chunk_text, document_passages
from mosaic.rag.dense import DenseRetriever, HybridRetriever
from mosaic.rag.evaluate import citation_validity, lexical_support, load_queries, retrieval_metrics


class TestCorpus(unittest.TestCase):
    def test_seed_corpus(self):
        corpus = load_corpus(include_ingested=False)
        self.assertGreaterEqual(len(corpus), 25)
        self.assertEqual(len({p.id for p in corpus}), len(corpus))
        self.assertTrue(all(p.source and p.text and "#" in p.id for p in corpus))

    def test_eval_queries_point_to_existing_passages(self):
        ids = {p.id for p in load_corpus(include_ingested=False)}
        for q in load_queries():
            self.assertTrue(set(q["relevant"]) <= ids, q)

    def test_chunking(self):
        text = " ".join(f"Sentence number {i} talks about nodules." for i in range(100))
        chunks = chunk_text(text, max_words=60, overlap_sentences=1)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c.split()) <= 66 for c in chunks))
        last_of_first = chunks[0].split(". ")[-1].rstrip(".")
        self.assertTrue(chunks[1].startswith(last_of_first))                     # one sentence of overlap

    def test_document_ingestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Guide Doc.txt"
            path.write_text("First sentence. " * 200)
            passages = document_passages(path, source="guide2020", max_words=50)
            self.assertTrue(passages[0].id.startswith("guide2020#guide-doc-"))


class TestRetrieval(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Nodules and the nodule"), ["nodule", "nodule"])

    def test_bm25_finds_specific_rule(self):
        r = build_retriever("bm25")
        hits = r.retrieve("Fleischner solid nodule 6 to 8 mm follow-up", k=3)
        self.assertIn("macmahon2017fleischner#solid-6-8", [h.id for h in hits])

    def test_metrics_sane(self):
        m = retrieval_metrics(build_retriever("bm25"), load_queries(), (1, 5))
        self.assertGreater(m["Recall@5"], 0.8)
        self.assertLessEqual(m["Recall@1"], m["Recall@5"])

    def test_hybrid_with_injected_encoder(self):
        passages = [Evidence("a#1", "a", "cats", "cats purr"), Evidence("b#1", "b", "dogs", "dogs bark")]
        encode = lambda texts: [[1.0, 0.0] if "cat" in t else [0.0, 1.0] for t in texts]  # noqa: E731
        dense = DenseRetriever(passages, encode=encode)
        self.assertEqual(dense.retrieve("cat", k=1)[0].id, "a#1")
        hybrid = HybridRetriever([BM25Retriever(passages), dense])
        self.assertEqual(hybrid.retrieve("dogs bark", k=1)[0].id, "b#1")


class TestCitationChecks(unittest.TestCase):
    def test_validity_and_support(self):
        ev = [Evidence("x#1", "x", "t", "CT at 6 to 12 months for a 7 mm solid nodule")]
        a = ClinicalAssessment("s", "low", [Recommendation("CT at 6 to 12 months", ["x#1"]),
                                            Recommendation("biopsy now", ["y#9"])])
        v = citation_validity(a, ev)
        self.assertEqual(v["valid_citations"], 0.5)
        self.assertTrue(lexical_support("CT at 6 to 12 months", ev)[0])
        self.assertFalse(lexical_support("immediate surgical resection", ev)[0])


if __name__ == "__main__":
    unittest.main()
