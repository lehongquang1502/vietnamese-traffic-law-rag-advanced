from collections import defaultdict

from src.config import FUSION_K, RRF_CONSTANT


def fuse(*rankings: list[int]) -> list[int]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, 1):
            scores[index] += 1 / (RRF_CONSTANT + rank)
    return sorted(scores, key=scores.get, reverse=True)[:FUSION_K]
