import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from src.evaluation.compare_baselines import naive_chunks, retrieval_scores
from src.generation.generator import answer
from src.ingestion.legal_parser import (
    classify_line,
    parse_lines,
    strip_recipient_footer,
)
from src.ingestion.store import ingest, load_corpus
from src.ingestion.text_splitter import build_chunks
from src.pipeline import Pipeline, reference_filter
from src.retrieval.hybrid_rrf import fuse
from src.retrieval.parent_resolver import resolve
from src.retrieval.quantities import covers, quantities


def document(key):
    return {
        "document_id": key,
        "source_file": "sample.pdf",
        "chapters": parse_lines(
            [
                "Chương I",
                "Mục 1",
                "Quy định chung",
                "Điều 6. Xe ô tô",
                "3. Phạt tiền",
                "a) Quá tốc độ",
                "b) Không thắt dây",
                "4. Nội dung khác",
                "Chương II",
                "Điều 55. Trách nhiệm thi hành",
            ]
        ),
    }


def test_headings_and_footer():
    assert classify_line("Mục 1 Chương III của Nghị định này")[0] == "text"
    assert classify_line("Mục 1. Phạm vi") == ("section", "1", "Phạm vi")
    assert classify_line("2")[0] == "text"
    assert strip_recipient_footer(["Nơi nhận:", "Ký tên"], "Kết thúc./.") == []
    assert strip_recipient_footer(["Kết thúc.", "Nơi nhận:", "Ký tên"], "") == [
        "Kết thúc."
    ]


def test_chunk_boundaries():
    parents, children = build_chunks(document("one"))
    assert len(parents) == 3 and len(children) == 4
    assert (
        parents[0]["text"]
        == "Điều 6. Xe ô tô\n3. Phạt tiền\na) Quá tốc độ\nb) Không thắt dây"
    )
    assert children[0]["parent_id"] == children[1]["parent_id"] == parents[0]["id"]
    assert children[0]["id"] == "one:article:6:clause:3:point:a"
    assert children[2]["id"] == "one:article:6:clause:4:child"
    assert children[3]["metadata"]["section_id"] == ""
    assert children[3]["id"] == "one:article:55:child"


@pytest.fixture
def document_workspace():
    # Use a fresh directory so Windows never needs to remove another user's test files.
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
        yield Path(directory)


def test_multiple_documents(document_workspace):
    tmp_path = document_workspace
    for key in ("one", "two"):
        source = tmp_path / f"{key}.json"
        source.write_text(json.dumps(document(key)), encoding="utf-8")
        ingest(source, key, tmp_path / "store")
    parents, children = load_corpus(tmp_path / "store")
    assert len(parents) == 6 and len(children) == 8
    ids = reference_filter("Điểm a Khoản 3 Điều 6", children)
    assert len(ids) == 2
    assert len(resolve([0, 1, 4], children, parents)) == 2
    pipeline = Pipeline(directory=tmp_path / "store")
    result, matches = pipeline.ask("Điểm a Khoản 3 Điều 6")
    assert len(matches) == 2 and "Quá tốc độ" in result
    assert {m["parent"]["metadata"]["document_id"] for m in matches} == {"one", "two"}
    with pytest.raises(ValueError):
        pipeline.ask("  ")


def test_fusion_and_evaluation():
    assert fuse([0, 1], [2, 1])[0] == 1
    parents, _ = build_chunks(document("one"))
    windows = naive_chunks({p["id"]: p for p in parents})
    assert windows[0]["parent"]["text"].count("Điều 6.") == 1
    assert retrieval_scores(["a", "b"], [["a"], ["c"]]) == {
        "precision": 0.2,
        "recall": 0.5,
        "hit": 1,
    }
    assert "Chưa đủ" in answer("Question", [])


def test_numeric_boundaries():
    assert covers("từ 05 km/h đến dưới 10 km/h", quantities("7 km/h"))
    assert not covers("từ 05 km/h đến dưới 10 km/h", quantities("10 km/h"))
    assert covers("từ 10 km/h đến 20 km/h", quantities("20 km/h"))
    assert not covers("trên 20 km/h", quantities("20 km/h"))
    assert covers(
        "chưa vượt quá 50 miligam/100 mililít", quantities("40 và 60 mg/100 ml")
    )
