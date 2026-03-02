"""Routing metrics: entropy, load balance, dead experts, overlap."""

import numpy as np
from typing import List


def routing_entropy(probs: np.ndarray) -> float:
    """
    Compute Shannon entropy of routing distribution.

    Args:
        probs: Routing probabilities (num_experts,) or (num_tokens, num_experts)

    Returns:
        Entropy in bits. Higher = more uniform routing.
        Max entropy for 64 experts = log2(64) = 6 bits
    """
    probs = np.asarray(probs, dtype=np.float64)

    if probs.ndim == 1:
        probs = probs[probs > 0]
        if len(probs) == 0:
            return 0.0
        return float(-np.sum(probs * np.log2(probs)))
    else:
        entropies = []
        for p in probs:
            p = p[p > 0]
            if len(p) == 0:
                entropies.append(0.0)
            else:
                entropies.append(-np.sum(p * np.log2(p)))
        return float(np.mean(entropies))


def load_balance_gini(expert_counts: np.ndarray) -> float:
    """
    Compute Gini coefficient for expert load balance.

    Args:
        expert_counts: Activation counts per expert (num_experts,)

    Returns:
        Gini coefficient in [0, 1].
        0 = perfect balance (all experts equal)
        1 = maximal imbalance (one expert does everything)
    """
    counts = np.asarray(expert_counts, dtype=np.float64)
    if np.sum(counts) == 0:
        return 0.0

    counts = np.sort(counts)
    n = len(counts)
    index = np.arange(1, n + 1)

    return float((2 * np.sum(index * counts) - (n + 1) * np.sum(counts)) / (n * np.sum(counts)))


def dead_experts(expert_counts: np.ndarray, threshold: int = 0) -> List[int]:
    """
    Identify experts with zero or near-zero activations.

    Args:
        expert_counts: Activation counts per expert (num_experts,)
        threshold: Count below which expert is considered dead (default: 0)

    Returns:
        List of expert IDs with count <= threshold
    """
    counts = np.asarray(expert_counts)
    return [int(i) for i, c in enumerate(counts) if c <= threshold]


def expert_overlap_jaccard(counts_a: np.ndarray, counts_b: np.ndarray) -> float:
    """
    Jaccard similarity between two expert usage histograms.

    Args:
        counts_a: First expert count vector (num_experts,)
        counts_b: Second expert count vector (num_experts,)

    Returns:
        Jaccard similarity in [0, 1].
        1 = identical usage patterns
        0 = completely disjoint usage
    """
    a = np.asarray(counts_a, dtype=np.float64)
    b = np.asarray(counts_b, dtype=np.float64)

    binary_a = (a > 0).astype(int)
    binary_b = (b > 0).astype(int)

    intersection = np.sum(binary_a & binary_b)
    union = np.sum(binary_a | binary_b)

    if union == 0:
        return 1.0

    return float(intersection / union)
