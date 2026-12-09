"""Tests for ingest_folder.py, the batch ingest script.

A fake poster stands in for the API, so nothing is sent anywhere. Files are
made up and written to a temporary folder.
"""

import pytest

import ingest_folder
from ingest_folder import IngestError, find_files, ingest_files, parse_metadata, request_body


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "acme-ai-pm.txt").write_text("AI Product Manager at Acme. Remote.", encoding="utf-8")
    (tmp_path / "beta-pm.md").write_text("# PM, LLM platform\nHybrid, NYC.", encoding="utf-8")
    (tmp_path / "README.md").write_text("About this folder.", encoding="utf-8")
    (tmp_path / "notes.csv").write_text("a,b", encoding="utf-8")
    (tmp_path / "profile.md").write_text("made-up profile", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=x", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.txt").write_text("not searched", encoding="utf-8")
    return tmp_path


class FakePoster:
    def __init__(self, fail_ids=()):
        self.bodies = []
        self.fail_ids = set(fail_ids)

    def __call__(self, body):
        self.bodies.append(body)
        if body["document_id"] in self.fail_ids:
            raise IngestError("HTTP 400: text is empty")
        return {"document_id": body["document_id"], "chunks_indexed": 3, "status": "indexed"}


def test_find_files_matches_default_globs_and_skips_readme(docs):
    names = [p.name for p in find_files(docs, ingest_folder.DEFAULT_GLOBS)]
    assert names == ["acme-ai-pm.txt", "beta-pm.md"]


def test_find_files_can_include_readme(docs):
    names = [p.name for p in find_files(docs, ["*.md"], include_readme=True)]
    assert names == ["README.md", "beta-pm.md"]


def test_profile_and_env_are_never_ingested_even_when_a_pattern_matches(docs):
    names = [p.name for p in find_files(docs, ["*", "profile.md", ".env"], include_readme=True)]
    assert "profile.md" not in names
    assert ".env" not in names


def test_find_files_rejects_a_missing_folder(tmp_path):
    with pytest.raises(IngestError):
        find_files(tmp_path / "nope", ["*.txt"])


def test_request_body_uses_stem_as_id_and_name_as_source(docs):
    body = request_body(docs / "acme-ai-pm.txt", {"tag": "posting"})
    assert body == {
        "document_id": "acme-ai-pm",
        "text": "AI Product Manager at Acme. Remote.",
        "metadata": {"tag": "posting", "source": "acme-ai-pm.txt"},
    }


def test_a_failed_file_is_reported_and_the_rest_still_run(docs):
    post = FakePoster(fail_ids={"acme-ai-pm"})
    results = ingest_files(find_files(docs, ["*.txt", "*.md"]), post)
    assert [b["document_id"] for b in post.bodies] == ["acme-ai-pm", "beta-pm"]
    assert results[0].error == "HTTP 400: text is empty" and results[0].chunks is None
    assert results[1].error is None and results[1].chunks == 3


def test_main_returns_1_when_any_file_fails(docs, capsys):
    assert ingest_folder.main([str(docs)], post=FakePoster(fail_ids={"beta-pm"})) == 1
    out = capsys.readouterr().out
    assert "1 of 2 files indexed, 3 chunks." in out
    assert "FAILED: HTTP 400" in out


def test_main_returns_0_and_sends_meta(docs):
    post = FakePoster()
    assert ingest_folder.main([str(docs), "--glob", "*.txt", "--meta", "tag=posting"], post=post) == 0
    assert post.bodies[0]["metadata"] == {"tag": "posting", "source": "acme-ai-pm.txt"}


def test_dry_run_sends_nothing(docs, capsys):
    post = FakePoster()
    assert ingest_folder.main([str(docs), "--dry-run"], post=post) == 0
    assert post.bodies == []
    assert "2 files would be sent" in capsys.readouterr().out


def test_no_matching_files_is_an_error(docs):
    assert ingest_folder.main([str(docs), "--glob", "*.pdf"], post=FakePoster()) == 2


@pytest.mark.parametrize("pair", ["novalue", "=x", "source=other.txt"])
def test_parse_metadata_rejects_bad_pairs(pair):
    with pytest.raises(IngestError):
        parse_metadata([pair])
