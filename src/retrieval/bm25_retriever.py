import re
import unicodedata

from pyvi import ViTokenizer
from rank_bm25 import BM25Okapi

from src.config import SEARCH_K


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).casefold().replace("xe máy", "xe mô tô")
    text = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=\d)(?=[a-z])", " ", text)
    words = re.findall(r"[^\W_]+(?:[.,/][0-9]+)*", text)
    segmented = ViTokenizer.tokenize(" ".join(words)).split()
    return words + [token for token in segmented if "_" in token]


def search_text(child: dict, parent: dict) -> str:
    meta = child["metadata"]
    heading = parent["text"].splitlines()[0]
    reference = (
        f"Điều {meta['article_id']} Khoản {meta['clause_id']} Điểm {meta['point_id']}"
    )
    return f"{heading} {reference} {child['text']}"


class LexicalIndex:
    def __init__(self, texts: list[str]):
        self.index = BM25Okapi([tokenize(text) for text in texts])

    def search(self, query: str) -> list[int]:
        scores = self.index.get_scores(tokenize(query))
        return [int(i) for i in scores.argsort()[::-1][:SEARCH_K] if scores[i] > 0]
