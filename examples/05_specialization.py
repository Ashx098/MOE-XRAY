#!/usr/bin/env python3
"""
Example 5: Expert Specialization Analysis

This example shows how to analyze which experts specialize in which categories.
"""

from moexray.core.routing_metrics import (
    compute_expert_specialization_index,
    analyze_specialization,
)
from pathlib import Path


def main():
    print("=" * 60)
    print("Expert Specialization Analysis")
    print("=" * 60)

    # Collect trace paths with labels
    traces_dir = Path("traces_80")

    if not traces_dir.exists():
        print("traces_80 directory not found - run with actual trace data")
        return

    trace_paths = []
    labels = []

    for trace_file in sorted(traces_dir.glob("*.jsonl")):
        # Extract category from filename (e.g., "code__001.jsonl" -> "code")
        category = trace_file.stem.split("__")[0]
        trace_paths.append(trace_file)
        labels.append(category)

    print(f"\nLoaded {len(trace_paths)} traces")
    print(f"Categories: {sorted(set(labels))}")

    # Compute specialization indices
    print("\n1. Computing Expert Specialization Indices...")
    print("-" * 60)

    spec_indices = compute_expert_specialization_index(trace_paths, labels)

    print(f"   Computed indices for {len(spec_indices)} experts")

    # Analyze specialization
    print("\n2. Analyzing Specialization Patterns...")
    print("-" * 60)

    results = analyze_specialization(trace_paths, labels, threshold=1.5)

    print(f"\n   Specialists per category (threshold > 1.5):")
    for category, experts in results["specialists_per_category"].items():
        print(f"     {category}: {len(experts)} specialists")
        if experts:
            top_experts = sorted(experts, key=lambda x: x["max_score"], reverse=True)[:3]
            for e in top_experts:
                print(f"       Expert {e['expert_id']}: score={e['max_score']:.2f}")

    print(f"\n   Top 5 specialized experts overall:")
    for spec in results["top_specialists"][:5]:
        print(
            f"     Expert {spec['expert_id']}: {spec['max_category']} (score={spec['max_score']:.2f})"
        )

    print("\n3. Interpretation:")
    print("-" * 60)
    print("   - Specialization index = P(expert|category) / P(expert)")
    print("   - Score > 1: Expert over-represented in category")
    print("   - Score < 1: Expert under-represented in category")
    print("   - High specialists indicate task-conditioned routing")


if __name__ == "__main__":
    main()
