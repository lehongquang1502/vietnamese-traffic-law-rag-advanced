import re
from pathlib import Path

from src.config import CONTEXT_K, DOCUMENTS, FUSION_K
from src.generation.generator import answer
from src.ingestion.store import load_corpus
from src.retrieval.bm25_retriever import LexicalIndex, search_text
from src.retrieval.dense_retriever import DenseIndex
from src.retrieval.hybrid_rrf import fuse
from src.retrieval.parent_resolver import resolve
from src.retrieval.quantities import covers, quantities
from src.retrieval.reranker import Reranker


def reference_filter(query: str, children: list[dict]) -> list[int] | None:
    """Resolve an unambiguous article reference before semantic ranking."""
    query = query.casefold()
    articles = re.findall(r"\bđiều\s+(\d+)\b", query)
    clauses = re.findall(r"\bkhoản\s+(\d+)\b", query)
    points = re.findall(r"\bđiểm\s+([a-zđ])\b", query)
    if len(articles) != 1 or len(clauses) > 1 or len(points) > 1:
        return None
    return [
        index
        for index, child in enumerate(children)
        if child["metadata"]["article_id"] == articles[0]
        and (not clauses or child["metadata"]["clause_id"] == clauses[0])
        and (not points or child["metadata"]["point_id"] == points[0])
    ]


class Pipeline:
    def __init__(
        self,
        backend: str = "local",
        directory: Path = DOCUMENTS,
        document_id: str | None = None,
    ):
        self.parents, self.children = load_corpus(directory)
        if document_id:
            self.children = [
                child
                for child in self.children
                if child["metadata"]["document_id"] == document_id
            ]
            if not self.children:
                raise ValueError(f"Unknown document ID: {document_id}")
            self.parents = {
                child["parent_id"]: self.parents[child["parent_id"]]
                for child in self.children
            }
        texts = [
            search_text(child, self.parents[child["parent_id"]])
            for child in self.children
        ]
        self.lexical = LexicalIndex(texts)
        self.dense = DenseIndex(texts, backend)
        self.reranker = Reranker(backend)

    def retrieve(self, query: str, limit: int = CONTEXT_K) -> list[dict]:
        if not query.strip():
            raise ValueError("Enter a question")
        if not 1 <= limit <= CONTEXT_K:
            raise ValueError("Choose between 1 and 5 contexts")
        lexical = self.lexical.search(query)
        dense = self.dense.search(query)
        merged = fuse(lexical, dense)
        exact = reference_filter(query, self.children)
        if exact is not None and not re.search(
            r"\b(?:và|so sánh|đồng thời)\b", query.casefold()
        ):
            eligible = set(exact)
            merged = [i for i in merged if i in eligible]
            merged.extend(i for i in exact if i not in merged)
        elif exact:
            merged = list(dict.fromkeys([*exact, *merged]))
        values = quantities(query)
        if values:
            merged.sort(
                key=lambda i: covers(self.children[i]["text"], values), reverse=True
            )
        matches = resolve(merged[:FUSION_K], self.children, self.parents)
        for match in matches:
            index = match["index"]
            match["bm25_rank"] = lexical.index(index) + 1 if index in lexical else None
            match["dense_rank"] = dense.index(index) + 1 if index in dense else None
            match["rrf_rank"] = merged.index(index) + 1
        ranked = self.reranker.rank(query, matches)
        if values:
            ranked.sort(key=lambda m: covers(m["child"]["text"], values), reverse=True)
        return ranked[:limit]

    def ask(
        self, query: str, use_llm: bool = False, limit: int = CONTEXT_K
    ) -> tuple[str, list[dict]]:
        matches = self.retrieve(query, limit)
        return answer(query, matches, use_llm), matches
