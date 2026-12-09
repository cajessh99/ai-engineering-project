"""Tests for eval_retrieval.py, the chunk size comparison.

A fake bag-of-words embedder stands in for OpenAI and Chroma runs in memory,
so these run offline. Documents and questions are made up.
"""

import hashlib
import json
import math

import argparse

import pytest

import eval_retrieval
from eval_retrieval import CachingEmbedder, ChunkSetting, QuestionResult, parse_setting, score

DIMENSIONS = 64


def fake_embed(texts):
    vectors = []
    for text in texts:
        v = [0.0] * DIMENSIONS
        for word in text.lower().split():
            word = word.strip(".,?!:;'\"()")
            if word:
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vectors.append([x / norm for x in v])
    return vectors


@pytest.fixture
def corpus(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "pay.txt").write_text(
        "Salary bands for product managers. Bonus paid yearly. " * 5, encoding="utf-8")
    (docs / "remote.txt").write_text(
        "Remote work is allowed three days a week from home. " * 5, encoding="utf-8")
    (docs / "README.md").write_text("Not a document.", encoding="utf-8")
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([
        {"question": "How many days can I work remote from home?", "expected_source": "remote.txt"},
        {"question": "When is the bonus paid for product managers?", "expected_source": "pay.txt"},
    ]), encoding="utf-8")
    return docs, questions


def test_parse_setting():
    assert parse_setting("800:100") == ChunkSetting(800, 100)
    assert parse_setting("500") == ChunkSetting(500, 0)


@pytest.mark.parametrize("bad", ["abc", "100:100", "0:0", "300:-1"])
def test_parse_setting_rejects_bad_values(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_setting(bad)


def test_score_counts_hits_within_k_and_mrr():
    results = [
        QuestionResult("a", "x.txt", 1, []),
        QuestionResult("b", "x.txt", 3, []),
        QuestionResult("c", "x.txt", None, []),
        QuestionResult("d", "x.txt", 2, []),
    ]
    assert score(results, 1) == {"hit_rate": 0.25, "mrr": 0.25}
    assert score(results, 3) == {"hit_rate": 0.75, "mrr": round((1 + 1 / 3 + 1 / 2) / 4, 4)}


def test_caching_embedder_embeds_each_text_once():
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return fake_embed(texts)

    caching = CachingEmbedder(embed)
    caching(["a b", "c d"])
    caching(["a b", "e f", "e f"])
    assert calls == [["a b", "c d"], ["e f"]]
    assert caching.texts_embedded == 3


def test_smaller_chunks_make_more_chunks_and_the_right_doc_ranks_first(corpus):
    docs, questions = corpus
    cases = eval_retrieval.load_cases(questions)
    paths = sorted(docs.glob("*.txt"))
    [big] = eval_retrieval.evaluate_setting(paths, cases, ChunkSetting(800, 100), [1, 3], fake_embed)
    [small] = eval_retrieval.evaluate_setting(paths, cases, ChunkSetting(100, 20), [1, 3], fake_embed)
    assert small.chunks > big.chunks
    assert big.scores["k=1"] == {"hit_rate": 1.0, "mrr": 1.0}
    assert [q.rank for q in big.questions] == [1, 1]


def test_main_prints_a_table_and_saves_json_without_document_text(corpus, tmp_path, capsys):
    docs, questions = corpus
    out = tmp_path / "results" / "run.json"
    code = eval_retrieval.main(
        ["--docs", str(docs), "--questions", str(questions), "--settings", "800:100", "100:20", "-k", "1", "3",
         "--out", str(out)],
        embed=fake_embed,
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "| dense | 800/100 |" in printed and "| dense | 100/20 |" in printed
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert [r["chunk_size"] for r in saved["results"]] == [800, 100]
    assert saved["documents"] == ["pay.txt", "remote.txt"]
    assert "Salary bands" not in out.read_text(encoding="utf-8")


def test_main_rejects_an_expected_source_that_is_not_a_document(corpus, tmp_path):
    docs, _ = corpus
    questions = tmp_path / "bad.json"
    questions.write_text(json.dumps([{"question": "q", "expected_source": "missing.txt"}]), encoding="utf-8")
    assert eval_retrieval.main(["--docs", str(docs), "--questions", str(questions)], embed=fake_embed) == 2


def test_hybrid_mode_scores_alongside_dense_from_one_index(corpus):
    docs, questions = corpus
    cases = eval_retrieval.load_cases(questions)
    results = eval_retrieval.evaluate_setting(
        sorted(docs.glob("*.txt")), cases, ChunkSetting(800, 100), [1], fake_embed, ["dense", "hybrid"]
    )
    assert [r.mode for r in results] == ["dense", "hybrid"]
    assert results[0].chunks == results[1].chunks
    assert results[1].scores["k=1"]["hit_rate"] == 1.0


def test_rerank_mode_reorders_candidates_with_the_scorer(corpus):
    docs, questions = corpus
    cases = eval_retrieval.load_cases(questions)
    calls = []

    def prefer_pay(query, texts):
        calls.append(len(texts))
        return [1.0 if "Salary" in t else 0.0 for t in texts]

    [dense, reranked] = eval_retrieval.evaluate_setting(
        sorted(docs.glob("*.txt")), cases, ChunkSetting(100, 20), [1], fake_embed, ["dense", "dense+rerank"], prefer_pay
    )
    assert reranked.mode == "dense+rerank"
    assert len(calls) == len(cases)
    # The scorer always prefers pay.txt, so the remote question now misses at k=1.
    assert [q.rank for q in reranked.questions] == [None, 1]
    assert dense.scores["k=1"]["hit_rate"] == 1.0


def test_unknown_mode_is_rejected(corpus):
    docs, _ = corpus
    with pytest.raises(ValueError):
        eval_retrieval.searcher(None, "sparse")
