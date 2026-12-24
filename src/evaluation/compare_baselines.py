import json
import os
from statistics import mean

from src.config import CONTEXT_K, EVALUATION
from src.generation.generator import answer
from src.pipeline import Pipeline
from src.retrieval.dense_retriever import DenseIndex


def naive_chunks(parents: dict) -> list[dict]:
    """Split each document into overlapping character windows, retaining source spans for scoring."""
    documents = {}
    for parent in parents.values():
        documents.setdefault(parent["metadata"]["document_id"], []).append(parent)
    chunks = []
    for passages in documents.values():
        text, spans, previous = "", [], None
        for parent in passages:
            article = parent["metadata"]["article_id"]
            passage = parent["text"]
            if previous == article:
                passage = passage.split("\n", 1)[1]
            start = len(text)
            text += passage + "\n"
            spans.append((start, len(text), parent))
            previous = article
        for start in range(0, len(text), 450):
            end = start + 500
            overlaps = [
                (min(end, b) - max(start, a), p)
                for a, b, p in spans
                if a < end and b > start
            ]
            owner = max(overlaps, key=lambda item: item[0])[1]
            window = {"text": text[start:end], "metadata": owner["metadata"]}
            chunks.append(
                {
                    "parent": window,
                    "child": window,
                    "ids": [p["id"] for _, p in overlaps],
                }
            )
            if end >= len(text):
                break
    return chunks


def retrieval_scores(expected: list[str], retrieved: list[list[str]]) -> dict:
    relevant = set(expected)
    hits = [bool(relevant.intersection(ids)) for ids in retrieved]
    covered = relevant.intersection({key for ids in retrieved for key in ids})
    return {
        "precision": sum(hits) / CONTEXT_K,
        "recall": len(covered) / len(relevant),
        "hit": int(bool(covered)),
    }


def compare(backend: str, use_llm: bool, ragas: bool) -> None:
    if use_llm and not os.getenv("GEMINI_API_KEY"):
        raise ValueError("Set GEMINI_API_KEY before running model-based evaluation")
    questions = json.loads((EVALUATION / "golden.json").read_text(encoding="utf-8"))
    pipeline = Pipeline(backend)
    missing = {
        key for row in questions for key in row["parents"]
    } - pipeline.parents.keys()
    if missing:
        raise ValueError(f"Missing benchmark sources: {sorted(missing)}")
    windows = naive_chunks(pipeline.parents)
    baseline = DenseIndex(
        [w["parent"]["text"] for w in windows],
        backend,
        getattr(pipeline.dense, "encoder", None),
    )
    output = EVALUATION / "results"
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in ("naive", "advanced"):
        rows, scores = [], []
        for row in questions:
            query = row["question"]
            if name == "naive":
                matches = [windows[i] for i in baseline.search(query)[:CONTEXT_K]]
                ids = [w["ids"] for w in matches]
            else:
                matches = pipeline.retrieve(query)
                ids = [[m["parent"]["id"]] for m in matches]
            scores.append(retrieval_scores(row["parents"], ids))
            rows.append(
                {
                    "user_input": query,
                    "reference": row["reference"],
                    "response": answer(query, matches, use_llm),
                    "retrieved_contexts": [m["parent"]["text"] for m in matches],
                }
            )
        summary[name] = {k: mean(s[k] for s in scores) for k in scores[0]}
        if ragas:
            from src.evaluation.evaluate_ragas import evaluate_rows

            summary[name].update(evaluate_rows(rows))
        (output / f"{backend}-{name}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(name, summary[name], flush=True)
    (output / f"{backend}-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    import altair as alt
    import pandas as pd

    table = (
        pd.DataFrame(summary)
        .rename_axis("metric")
        .reset_index()
        .melt("metric", var_name="system", value_name="score")
    )
    chart = (
        alt.Chart(table)
        .mark_bar()
        .encode(
            x="metric:N",
            xOffset="system:N",
            y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1])),
            color="system:N",
            tooltip=["metric", "system", "score"],
        )
        .properties(
            title=f"Retrieval benchmark · {backend} · {len(questions)} questions",
            width=560,
        )
    )
    chart.save(output / f"{backend}-comparison.html")
