"""
Rule deduplication using embedding-based semantic similarity.

When an LLM client with embedding support is available, uses cosine similarity
to cluster and deduplicate rules. Falls back to keyword-signature dedup otherwise.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a < 1e-9 or norm_b < 1e-9:
        return 0.0
    return dot / (norm_a * norm_b)


def _greedy_cluster(
    embeddings: List[List[float]],
    threshold: float = 0.85,
) -> List[List[int]]:
    """
    Greedy clustering: iterate through rules; assign each to the first
    existing cluster whose centroid is within `threshold` similarity,
    or create a new cluster.
    """
    clusters: List[List[int]] = []
    centroids: List[List[float]] = []

    for i, emb in enumerate(embeddings):
        best_cluster = -1
        best_sim = -1.0

        for ci, centroid in enumerate(centroids):
            sim = cosine_similarity(emb, centroid)
            if sim > best_sim:
                best_sim = sim
                best_cluster = ci

        if best_sim >= threshold and best_cluster >= 0:
            clusters[best_cluster].append(i)
        else:
            clusters.append([i])
            centroids.append(list(emb))

    return clusters


def _select_representative(rules: List[str], indices: List[int]) -> str:
    """From a cluster, pick the longest (most detailed) rule as representative."""
    best = indices[0]
    for idx in indices[1:]:
        if len(rules[idx]) > len(rules[best]):
            best = idx
    return rules[best]


def deduplicate_rules_embedding(
    rules: List[str],
    llm: Any,
    similarity_threshold: float = 0.85,
    embedding_model: str = "BAAI/bge-m3",
) -> List[str]:
    """
    Deduplicate rules using embedding similarity.

    1. Embed all rules in batch
    2. Greedy-cluster by cosine similarity
    3. Keep the longest rule per cluster (most detailed)

    Args:
        rules: list of rule strings
        llm: LLM client with .embed() method
        similarity_threshold: cosine similarity threshold for merging (0.85 is fairly conservative)
        embedding_model: which model to use for embeddings

    Returns:
        deduplicated list of rules, preserving original order of representatives
    """
    if not rules:
        return []

    embeddings = llm.embed(rules, model=embedding_model)

    clusters = _greedy_cluster(embeddings, threshold=similarity_threshold)

    representatives: List[Tuple[int, str]] = []
    for cluster_indices in clusters:
        rep = _select_representative(rules, cluster_indices)
        min_idx = min(cluster_indices)
        representatives.append((min_idx, rep))

    representatives.sort(key=lambda x: x[0])
    return [rep for _, rep in representatives]


def deduplicate_rules_smart(
    rules: List[str],
    llm: Optional[Any] = None,
    similarity_threshold: float = 0.85,
    keyword_dedup_fn=None,
) -> List[str]:
    """
    Smart dedup: try embedding-based first, fall back to keyword-based.

    Args:
        rules: list of rule strings
        llm: optional LLM client (must have .embed() method)
        similarity_threshold: cosine sim threshold for embedding dedup
        keyword_dedup_fn: fallback function(rules) -> deduped_rules

    Returns:
        deduplicated rules
    """
    if llm is not None and hasattr(llm, 'embed'):
        try:
            test_emb = llm.embed(["test"], model="BAAI/bge-m3")
            if test_emb and len(test_emb[0]) > 1 and any(v != 0.0 for v in test_emb[0]):
                return deduplicate_rules_embedding(
                    rules, llm,
                    similarity_threshold=similarity_threshold,
                )
        except Exception:
            pass

    if keyword_dedup_fn is not None:
        return keyword_dedup_fn(rules)

    return rules
