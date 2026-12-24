from src.config import RERANKER_MODEL
from src.retrieval.bm25_retriever import tokenize
from src.retrieval.dense_retriever import model_path


class Reranker:
    def __init__(self, backend: str):
        self.model = None
        if backend == "bge":
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(
                model_path(RERANKER_MODEL), max_length=512, device="cpu"
            )

    def rank(self, query: str, matches: list[dict]) -> list[dict]:
        if not matches:
            return []
        if self.model:
            pairs = [(query, match["parent"]["text"]) for match in matches]
            scores = self.model.predict(pairs, batch_size=4, show_progress_bar=False)
        else:
            terms = set(tokenize(query))
            scores = []
            for match in matches:
                heading = match["parent"]["text"].splitlines()[0]
                heading_words = set(tokenize(heading))
                child_words = set(tokenize(match["child"]["text"]))
                scores.append(len(terms & heading_words) + 2 * len(terms & child_words))
        for match, score in zip(matches, scores, strict=True):
            match["score"] = float(score)
        return sorted(matches, key=lambda item: item["score"], reverse=True)
