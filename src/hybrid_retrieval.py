"""Reciprocal Rank Fusion combines ranks without mixing incompatible scores."""
from collections import defaultdict


def reciprocal_rank_fusion(rankings: list[list[int]], constant: int = 60) -> list[tuple[int, float]]:
    if constant < 1:
        raise ValueError('RRF constant must be positive.')
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(dict.fromkeys(ranking), 1):
            scores[idx] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
