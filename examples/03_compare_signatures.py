#!/usr/bin/env python3
"""
Example 3: Comparing Routing Signatures

This example shows how to compare routing signatures across different traces
to analyze task-conditioned routing behavior.
"""

from moexray.core.routing_metrics import compute_routing_signature
import numpy as np


def main():
    print("=" * 60)
    print("Comparing Routing Signatures Across Categories")
    print("=" * 60)

    # Define trace pairs to compare
    comparisons = [
        ("traces_80/code__001.jsonl", "traces_80/code__002.jsonl", "code vs code"),
        ("traces_80/code__001.jsonl", "traces_80/math__001.jsonl", "code vs math"),
        ("traces_80/math__001.jsonl", "traces_80/story__001.jsonl", "math vs story"),
        ("traces_80/story__001.jsonl", "traces_80/factual__001.jsonl", "story vs factual"),
    ]

    print("\nCosine Similarity Matrix:")
    print("-" * 60)

    for path_a, path_b, label in comparisons:
        try:
            sig_a = compute_routing_signature(path_a)
            sig_b = compute_routing_signature(path_b)

            similarity = sig_a.cosine_similarity(sig_b)
            distance = sig_a.euclidean_distance(sig_b)

            print(f"{label:25s} sim={similarity:.4f}  dist={distance:.4f}")
        except FileNotFoundError as e:
            print(f"{label:25s} [file not found]")

    print("\n" + "-" * 60)
    print("\nInterpretation:")
    print("  - Same category traces should have higher similarity")
    print("  - Different category traces should have lower similarity")
    print("  - Cohen's d = 1.44 indicates strong category separation")


if __name__ == "__main__":
    main()
