"""Tests for eval_retrieval.py, the chunk size comparison.

A fake bag-of-words embedder stands in for OpenAI and Chroma runs in memory,
so these run offline. Documents and questions are made up.
"""

import hashlib
import json
from pathlib import Path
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
    assert score(results, 1)["hit_rate"] == 0.25 and score(results, 1)["mrr"] == 0.25
    assert score(results, 3)["hit_rate"] == 0.75
    assert score(results, 3)["mrr"] == round((1 + 1 / 3 + 1 / 2) / 4, 4)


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
    assert big.scores["k=1"]["hit_rate"] == 1.0 and big.scores["k=1"]["mrr"] == 1.0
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



# Answer-level scoring (expected_text)


def test_normalize_ignores_case_and_line_wraps():
    assert eval_retrieval.contains_answer("must be reported\n  within One hour", ["reported within one hour"])
    assert not eval_retrieval.contains_answer("reported within two hours", ["reported within one hour"])


def test_score_answer_level_counts_only_labeled_questions():
    results = [
        QuestionResult("a", "x.txt", 1, [], answer_rank=2, labeled=True),
        QuestionResult("b", "x.txt", 1, [], answer_rank=None, labeled=True),
        QuestionResult("c", "x.txt", 1, [], labeled=False),
    ]
    s = score(results, 3)
    assert s["hit_rate"] == 1.0  # every document found
    assert s["answer_hit_rate"] == 0.5 and s["answer_mrr"] == 0.25  # 1 of the 2 labeled answers, at rank 2


def test_load_cases_accepts_a_string_or_a_list_of_snippets(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(json.dumps([
        {"question": "q1", "expected_source": "a.txt", "expected_text": "one"},
        {"question": "q2", "expected_source": "a.txt", "expected_text": ["two", "three"], "coverage": "partial"},
        {"question": "q3", "expected_source": "a.txt"},
    ]), encoding="utf-8")
    cases = eval_retrieval.load_cases(path)
    assert [c.expected_text for c in cases] == [["one"], ["two", "three"], []]
    assert [c.coverage for c in cases] == ["full", "partial", "full"]


@pytest.fixture
def answer_corpus(tmp_path):
    """One document whose answer is a single sentence among unrelated filler."""
    docs = tmp_path / "docs"
    docs.mkdir()
    filler = "Remote work is allowed from home on some days. " * 8
    (docs / "policy.txt").write_text(
        filler + "\n\nLost laptops must be reported\nwithin one hour to the security desk.\n\n" + filler,
        encoding="utf-8",
    )
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([
        {"question": "How many days can I work remote from home?", "expected_source": "policy.txt",
         "expected_text": "within one hour to the security desk"},
    ]), encoding="utf-8")
    return docs, questions


def test_answer_level_misses_when_only_another_chunk_of_the_document_comes_back(answer_corpus):
    docs, questions = answer_corpus
    cases = eval_retrieval.load_cases(questions)
    [result] = eval_retrieval.evaluate_setting(sorted(docs.glob("*.txt")), cases, ChunkSetting(200, 0), [1], fake_embed)
    q = result.questions[0]
    assert q.rank == 1  # the document is found...
    assert q.answer_rank is None  # ...but the top chunk is filler, not the answer
    assert result.scores["k=1"]["hit_rate"] == 1.0
    assert result.scores["k=1"]["answer_hit_rate"] == 0.0


def test_a_chunk_size_that_splits_the_answer_is_reported(answer_corpus):
    docs, questions = answer_corpus
    cases = eval_retrieval.load_cases(questions)
    paths = sorted(docs.glob("*.txt"))
    [whole] = eval_retrieval.evaluate_setting(paths, cases, ChunkSetting(200, 0), [1], fake_embed)
    [split] = eval_retrieval.evaluate_setting(paths, cases, ChunkSetting(20, 0), [1], fake_embed)
    assert whole.answer_split == []
    assert split.answer_split == ["How many days can I work remote from home?"]


def test_main_rejects_an_answer_label_that_is_not_in_its_document(answer_corpus, tmp_path, capsys):
    docs, _ = answer_corpus
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([
        {"question": "q", "expected_source": "policy.txt", "expected_text": "within two hours"},
    ]), encoding="utf-8")
    assert eval_retrieval.main(["--docs", str(docs), "--questions", str(bad)], embed=fake_embed) == 2
    assert "'within two hours' is not in policy.txt" in capsys.readouterr().err


def test_main_prints_both_levels(answer_corpus, capsys):
    docs, questions = answer_corpus
    assert eval_retrieval.main(
        ["--docs", str(docs), "--questions", str(questions), "--settings", "200:0", "-k", "1"], embed=fake_embed
    ) == 0
    out = capsys.readouterr().out
    assert "Document level" in out and "Answer level" in out
    assert "document retrieved at rank 1, but not the answer chunk" in out


def test_the_northwind_labels_match_their_documents():
    """The committed labels hold verbatim text; checked against the docs only when the course folder is present."""
    docs = Path(__file__).parent.parent / "AI-Internship" / "ai-engineering-bootcamp" / "rag-vector-databases" / "northwind-sample-docs"
    if not docs.is_dir():
        pytest.skip("Northwind sample docs not on this machine")
    cases = eval_retrieval.load_cases(eval_retrieval.DEFAULT_QUESTIONS)
    assert all(c.expected_text for c in cases)
    assert eval_retrieval.check_labels(sorted(docs.glob("*.txt")), cases) == []
