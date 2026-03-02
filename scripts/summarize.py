"""Summarize a trace.jsonl file: expert load, imbalance, entropy."""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_trace(path: Path):
    meta = None
    steps = []
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            if obj["type"] == "meta":
                meta = obj["meta"]
            else:
                steps.append(obj["step"])
    return meta, steps


def compute_expert_load(steps, num_experts=64):
    """Count how often each expert appears in top-k per layer."""
    layer_counts = defaultdict(lambda: defaultdict(int))

    for step in steps:
        for layer_idx, experts in enumerate(step["topk_experts"]):
            for exp in experts:
                layer_counts[layer_idx][exp] += 1

    return layer_counts


def compute_entropy_distribution(steps):
    """Compute routing entropy per layer across all tokens."""
    layer_entropies = defaultdict(list)

    for step in steps:
        for layer_idx, probs in enumerate(step["topk_probs"]):
            p = np.array(probs)
            p = p / p.sum()
            entropy = -np.sum(p * np.log2(p + 1e-9))
            layer_entropies[layer_idx].append(entropy)

    stats = {}
    for layer_idx, entropies in layer_entropies.items():
        stats[layer_idx] = {
            "mean": np.mean(entropies),
            "std": np.std(entropies),
            "min": np.min(entropies),
            "max": np.max(entropies),
        }
    return stats


def compute_imbalance(layer_counts, num_experts=64):
    """Compute max/mean ratio and Gini coefficient per layer."""
    imbalance = {}

    for layer_idx, counts in layer_counts.items():
        arr = np.array([counts.get(i, 0) for i in range(num_experts)])
        if arr.sum() == 0:
            continue

        max_count = arr.max()
        mean_count = arr.mean()
        max_mean_ratio = max_count / mean_count if mean_count > 0 else float("inf")

        sorted_arr = np.sort(arr)
        n = len(sorted_arr)
        cumsum = np.cumsum(sorted_arr)
        gini = (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n if cumsum[-1] > 0 else 0

        imbalance[layer_idx] = {
            "max_mean_ratio": max_mean_ratio,
            "gini": gini,
            "dead_experts": int((arr == 0).sum()),
        }

    return imbalance


def find_dead_experts(layer_counts, num_experts=64):
    """Find experts that are never selected across all layers."""
    dead_per_layer = {}
    globally_dead = set(range(num_experts))

    for layer_idx in sorted(layer_counts.keys()):
        counts = layer_counts[layer_idx]
        alive = set(counts.keys())
        dead = set(range(num_experts)) - alive
        dead_per_layer[layer_idx] = sorted(dead)
        globally_dead &= dead

    return dead_per_layer, sorted(globally_dead)


def print_summary(path: Path):
    meta, steps = load_trace(path)
    num_experts = meta.get("num_experts", 64)

    print("=" * 60)
    print("TRACE SUMMARY")
    print("=" * 60)
    print(f"Model: {meta['model_id']}")
    print(f"Quant: {meta['quant']}")
    print(f"Prompt: {meta['prompt'][:60]}...")
    print(f"Layers: {meta.get('num_layers', 'N/A')}, Experts: {num_experts}")
    print(
        f"Prompt tokens: {meta.get('prompt_tokens', sum(1 for s in steps if s['step_type'] == 'prompt'))}"
    )
    print(f"Generated tokens: {sum(1 for s in steps if s['step_type'] == 'gen')}")
    print(f"Top-k experts: {meta['top_k_experts']}")
    print()

    layer_counts = compute_expert_load(steps, num_experts)
    imbalance = compute_imbalance(layer_counts, num_experts)
    entropy_stats = compute_entropy_distribution(steps)
    dead_per_layer, globally_dead = find_dead_experts(layer_counts, num_experts)

    print("-" * 60)
    print("PER-LAYER EXPERT LOAD (top 5 experts by usage)")
    print("-" * 60)
    for layer_idx in sorted(layer_counts.keys()):
        counts = layer_counts[layer_idx]
        top5 = sorted(counts.items(), key=lambda x: -x[1])[:5]
        top5_str = ", ".join(f"E{e}:{c}" for e, c in top5)
        print(f"Layer {layer_idx:2d}: {top5_str}")
    print()

    print("-" * 60)
    print("IMBALANCE METRICS")
    print("-" * 60)
    print(f"{'Layer':<8} {'Max/Mean':<12} {'Gini':<10} {'Dead':<6}")
    print("-" * 40)
    for layer_idx in sorted(imbalance.keys()):
        ib = imbalance[layer_idx]
        print(
            f"{layer_idx:<8} {ib['max_mean_ratio']:<12.2f} {ib['gini']:<10.3f} {ib['dead_experts']:<6}"
        )
    print()

    print("-" * 60)
    print("ENTROPY DISTRIBUTION (bits)")
    print("-" * 60)
    print(f"{'Layer':<8} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}")
    print("-" * 48)
    for layer_idx in sorted(entropy_stats.keys()):
        s = entropy_stats[layer_idx]
        print(
            f"{layer_idx:<8} {s['mean']:<10.3f} {s['std']:<10.3f} {s['min']:<10.3f} {s['max']:<10.3f}"
        )
    print()

    print("-" * 60)
    print("DEAD EXPERTS")
    print("-" * 60)
    print(f"Globally dead (never selected in any layer): {globally_dead}")
    layers_with_dead = [l for l, d in dead_per_layer.items() if d]
    if layers_with_dead:
        print(f"Layers with dead experts: {layers_with_dead}")
    else:
        print("No dead experts in any layer.")
    print()

    print("=" * 60)
    print("AGGREGATED METRICS")
    print("=" * 60)
    all_gini = [ib["gini"] for ib in imbalance.values()]
    all_max_mean = [ib["max_mean_ratio"] for ib in imbalance.values()]
    all_entropy = [s["mean"] for s in entropy_stats.values()]

    print(f"Mean Gini coefficient: {np.mean(all_gini):.4f}")
    print(f"Mean Max/Mean ratio: {np.mean(all_max_mean):.2f}")
    print(f"Mean routing entropy: {np.mean(all_entropy):.3f} bits")
    print(f"Total dead experts (global): {len(globally_dead)}")


if __name__ == "__main__":
    import sys

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("trace.jsonl")
    print_summary(path)
