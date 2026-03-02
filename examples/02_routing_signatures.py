#!/usr/bin/env python3
"""
Example 2: Computing Routing Signatures

This example shows how to compute and compare routing signatures.
"""

from moexray.core.routing_metrics import (
    compute_routing_signature,
    compute_routing_stability,
    aggregate_stability_stats,
)
from moexray.core.metrics import routing_entropy, load_balance_gini, dead_experts
import numpy as np


def main():
    # Path to a trace file
    trace_path = "traces_80/code__001.jsonl"

    print("=" * 60)
    print("Routing Signature Analysis")
    print("=" * 60)

    # 1. Compute routing signature
    print("\n1. Computing routing signature...")
    signature = compute_routing_signature(trace_path)

    print(f"   Signature dimension: {len(signature.vector)}")
    print(f"   Number of layers: {signature.num_layers}")
    print(f"   Experts per layer: {signature.num_experts}")
    print(f"   Is normalized: {signature.normalized}")

    # 2. Compute routing stability
    print("\n2. Computing routing stability...")
    stability_results = compute_routing_stability(trace_path)
    stability_stats = aggregate_stability_stats(stability_results)

    print(f"   Hard stability: {stability_stats['hard_stability']['mean']:.4f}")
    print(f"   Soft stability: {stability_stats['soft_stability']['mean']:.4f}")
    print(f"   Number of tokens: {len(stability_results)}")

    # 3. Load balance metrics
    print("\n3. Computing load balance metrics...")

    # Get expert counts from signature
    expert_counts = (signature.vector * 1000).astype(int)  # Denormalize

    gini = load_balance_gini(expert_counts)
    entropy = routing_entropy(expert_counts / expert_counts.sum())
    dead = dead_experts(expert_counts, threshold=0)

    print(f"   Gini coefficient: {gini:.4f}")
    print(f"   Routing entropy: {entropy:.4f} bits")
    print(f"   Max entropy (64 experts): {np.log2(64):.4f} bits")
    print(f"   Dead experts: {len(dead)}")

    # 4. Interpretation
    print("\n4. Interpretation:")
    print(f"   - Low stability (~0.02) is NORMAL for MoE models")
    print(f"   - Gini < 0.2 indicates good load balance")
    print(f"   - High entropy (> 5 bits) indicates diverse expert usage")


if __name__ == "__main__":
    main()
