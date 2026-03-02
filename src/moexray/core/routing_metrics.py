"""Core routing metrics: stability, signature, specialization.

These metrics transform raw traces into quantified insights for research
and production monitoring.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial.distance import cosine
from scipy.stats import entropy as scipy_entropy


@dataclass
class RoutingStabilityResult:
    """Per-token routing stability analysis."""

    token_position: int
    token_str: str
    hard_stability: float  # 0.0 to 1.0 (top-1 match fraction)
    soft_stability: float  # 0.0 to 1.0 (KL divergence based)
    top1_experts: List[int]  # Top-1 expert at each layer
    transitions: int  # Number of layer-to-layer transitions (hard)
    kl_divergences: List[float]  # KL div between adjacent layers


@dataclass
class RoutingSignature:
    """High-dimensional routing fingerprint for a prompt/trace."""

    vector: np.ndarray  # Shape: (num_layers * num_experts,)
    num_layers: int
    num_experts: int
    normalized: bool

    def cosine_similarity(self, other: "RoutingSignature") -> float:
        """Compute cosine similarity with another signature."""
        if self.vector.shape != other.vector.shape:
            raise ValueError(f"Shape mismatch: {self.vector.shape} vs {other.vector.shape}")
        return 1 - cosine(self.vector, other.vector)

    def euclidean_distance(self, other: "RoutingSignature") -> float:
        """Compute Euclidean distance with another signature."""
        return np.linalg.norm(self.vector - other.vector)


@dataclass
class ExpertSpecialization:
    """Per-expert specialization analysis across categories."""

    expert_id: int
    category_counts: Dict[str, int]  # Count per category
    total_appearances: int
    specialization_ratios: Dict[str, float]  # P(expert|category) / P(expert)


def compute_routing_stability(
    trace_path: Path,
    step_type: str = None,  # "prompt", "gen", or None for all
) -> List[RoutingStabilityResult]:
    """Compute routing stability for each token in trace.

    Hard stability = fraction of adjacent layer pairs where top-1 expert matches.
    Soft stability = based on KL divergence between adjacent layer distributions.

    Args:
        trace_path: Path to trace.jsonl file
        step_type: Filter by "prompt" or "gen", or None for all

    Returns:
        List of RoutingStabilityResult per token
    """
    results = []
    num_experts = None

    # First pass: get num_experts
    with open(trace_path) as f:
        for line in f:
            obj = json.loads(line)
            if obj["type"] == "meta":
                num_experts = obj["meta"]["num_experts"]
                break

    if num_experts is None:
        raise ValueError("Could not determine num_experts from trace")

    with open(trace_path) as f:
        for line in f:
            obj = json.loads(line)
            if obj["type"] != "step":
                continue

            step = obj["step"]

            # Filter by step type if specified
            if step_type and step["step_type"] != step_type:
                continue

            # Extract distributions and top-1 at each layer
            layer_distributions = []
            top1_experts = []

            for experts, probs in zip(step["topk_experts"], step["topk_probs"]):
                # Create full 64-dim distribution (sparse)
                full_dist = np.zeros(num_experts)
                for exp, prob in zip(experts, probs):
                    full_dist[exp] = prob

                # Normalize to ensure it's a proper distribution
                if full_dist.sum() > 0:
                    full_dist = full_dist / full_dist.sum()

                layer_distributions.append(full_dist)

                # Top-1 for hard stability
                top1_idx = int(np.argmax(probs))
                top1_experts.append(experts[top1_idx])

            # HARD STABILITY: fraction where top-1 matches
            num_layers = len(top1_experts)
            hard_matches = sum(
                1 for i in range(num_layers - 1) if top1_experts[i] == top1_experts[i + 1]
            )
            hard_stability = hard_matches / (num_layers - 1) if num_layers > 1 else 1.0
            hard_transitions = num_layers - 1 - hard_matches

            # SOFT STABILITY: based on KL divergence between adjacent layers
            # Lower KL = more similar = higher stability
            kl_divs = []
            for i in range(num_layers - 1):
                p = layer_distributions[i]
                q = layer_distributions[i + 1]
                # KL(p||q) with smoothing
                kl = np.sum(p * np.log((p + 1e-10) / (q + 1e-10)))
                kl_divs.append(kl)

            # Convert KL to stability score: 1 / (1 + KL)
            # KL=0 → stability=1, KL→∞ → stability→0
            avg_kl = np.mean(kl_divs) if kl_divs else 0
            soft_stability = 1.0 / (1.0 + avg_kl)

            results.append(
                RoutingStabilityResult(
                    token_position=step["token_position"],
                    token_str=step["token_str"],
                    hard_stability=hard_stability,
                    soft_stability=soft_stability,
                    top1_experts=top1_experts,
                    transitions=hard_transitions,
                    kl_divergences=kl_divs,
                )
            )

    return results


def aggregate_stability_stats(results: List[RoutingStabilityResult]) -> Dict:
    """Aggregate stability statistics across tokens."""
    hard_scores = [r.hard_stability for r in results]
    soft_scores = [r.soft_stability for r in results]

    return {
        "hard": {
            "mean": np.mean(hard_scores),
            "std": np.std(hard_scores),
            "min": np.min(hard_scores),
            "max": np.max(hard_scores),
            "median": np.median(hard_scores),
        },
        "soft": {
            "mean": np.mean(soft_scores),
            "std": np.std(soft_scores),
            "min": np.min(soft_scores),
            "max": np.max(soft_scores),
            "median": np.median(soft_scores),
        },
        "tokens_analyzed": len(results),
        "high_hard_stability": sum(1 for s in hard_scores if s > 0.8),
        "low_hard_stability": sum(1 for s in hard_scores if s < 0.2),
        "high_soft_stability": sum(1 for s in soft_scores if s > 0.8),
        "low_soft_stability": sum(1 for s in soft_scores if s < 0.2),
    }


def compare_signatures(
    sig_a: RoutingSignature, sig_b: RoutingSignature, label_a: str = "A", label_b: str = "B"
) -> Dict:
    """Compare two routing signatures and return metrics."""
    return {
        "cosine_similarity": sig_a.cosine_similarity(sig_b),
        "euclidean_distance": sig_a.euclidean_distance(sig_b),
        "label_a": label_a,
        "label_b": label_b,
        "dimensions": sig_a.vector.shape[0],
    }


def compute_routing_signature(
    trace_path: Path,
    normalize: bool = True,
    step_type: str = None,
    token_filter: callable = None,
) -> RoutingSignature:
    """Compute routing signature vector for a trace.

    Creates a high-dimensional fingerprint: concat expert frequencies per layer.

    Args:
        trace_path: Path to trace.jsonl file
        normalize: If True, L2-normalize the signature
        step_type: Filter by "prompt" or "gen", or None for all
        token_filter: Optional function(token_str) -> bool to filter tokens

    Returns:
        RoutingSignature object
    """
    num_layers = None
    num_experts = None

    # Get metadata
    with open(trace_path) as f:
        for line in f:
            obj = json.loads(line)
            if obj["type"] == "meta":
                num_layers = obj["meta"]["num_layers"]
                num_experts = obj["meta"]["num_experts"]
                break

    if num_layers is None or num_experts is None:
        raise ValueError("Could not determine dimensions from trace metadata")

    # Initialize frequency counts: (num_layers, num_experts)
    frequencies = np.zeros((num_layers, num_experts))

    with open(trace_path) as f:
        for line in f:
            obj = json.loads(line)
            if obj["type"] != "step":
                continue

            step = obj["step"]

            # Filter by step type if specified
            if step_type and step["step_type"] != step_type:
                continue

            # Apply token filter if specified
            if token_filter and not token_filter(step["token_str"]):
                continue

            # Count expert appearances per layer
            for layer_idx, experts in enumerate(step["topk_experts"]):
                for expert_id in experts:
                    frequencies[layer_idx, expert_id] += 1

    # Flatten to create signature vector
    signature_vector = frequencies.flatten()

    # Normalize if requested
    if normalize:
        norm = np.linalg.norm(signature_vector)
        if norm > 0:
            signature_vector = signature_vector / norm

    return RoutingSignature(
        vector=signature_vector,
        num_layers=num_layers,
        num_experts=num_experts,
        normalized=normalize,
    )


def compute_split_signatures(trace_path: Path) -> Dict[str, RoutingSignature]:
    """Compute signatures for prompt-only, gen-only, and combined.

    Returns dict with keys: 'prompt', 'generated', 'combined'
    """
    return {
        "prompt": compute_routing_signature(trace_path, step_type="prompt"),
        "generated": compute_routing_signature(trace_path, step_type="gen"),
        "combined": compute_routing_signature(trace_path, step_type=None),
    }


def compute_token_type_signatures(trace_path: Path) -> Dict[str, RoutingSignature]:
    """Compute signatures stratified by token type.

    Returns dict with keys: 'alphabetic', 'numeric', 'punctuation', 'code_symbols'
    """
    import re

    def is_alphabetic(token: str) -> bool:
        """Letters and words."""
        return bool(re.search(r"[a-zA-Z]", token))

    def is_numeric(token: str) -> bool:
        """Numbers and digits."""
        return bool(re.search(r"\d", token))

    def is_punctuation(token: str) -> bool:
        """Pure punctuation (no alphanumeric)."""
        return bool(re.match(r"^[^a-zA-Z0-9\s]+$", token))

    def is_code_symbol(token: str) -> bool:
        """Code-specific: brackets, operators, indentation."""
        code_chars = set("{}[]()<>=+-*/|&^%~!@#$;:.,\\`'\"_")
        return any(c in code_chars for c in token) and not token.isalnum()

    signatures = {}

    # Try each filter
    for name, filter_fn in [
        ("alphabetic", is_alphabetic),
        ("numeric", is_numeric),
        ("punctuation", is_punctuation),
        ("code_symbols", is_code_symbol),
    ]:
        try:
            sig = compute_routing_signature(trace_path, token_filter=filter_fn)
            signatures[name] = sig
        except Exception as e:
            signatures[name] = None

    return signatures


@dataclass
class ExpertSpecializationIndex:
    """Per-expert specialization scores across categories."""

    expert_id: int
    category_scores: Dict[str, float]  # category -> specialization ratio
    max_category: str
    max_score: float


def compute_expert_specialization_index(
    trace_paths: List[Path],
    labels: List[str],  # category label for each trace
) -> List[ExpertSpecializationIndex]:
    """Compute expert specialization index across categories.

    For each expert, compute P(expert | category) / P(expert)
    Ratio > 1 suggests over-representation (evidence of specialization)
    Ratio ≈ 1 suggests no specialization

    Args:
        trace_paths: List of trace files (one per prompt)
        labels: Category label for each trace

    Returns:
        List of ExpertSpecializationIndex with scores per category
    """
    if len(trace_paths) != len(labels):
        raise ValueError("Number of traces must match number of labels")

    unique_categories = list(set(labels))
    num_categories = len(unique_categories)

    # Get dimensions from first trace
    num_experts = None
    with open(trace_paths[0]) as f:
        for line in f:
            obj = json.loads(line)
            if obj["type"] == "meta":
                num_experts = obj["meta"]["num_experts"]
                break

    if num_experts is None:
        raise ValueError("Could not determine num_experts")

    # Count expert usage per category: {category: [expert_counts]}
    category_counts = {cat: np.zeros(num_experts) for cat in unique_categories}
    category_total_tokens = {cat: 0 for cat in unique_categories}

    # Overall counts (marginal distribution)
    overall_counts = np.zeros(num_experts)
    total_tokens = 0

    for trace_path, label in zip(trace_paths, labels):
        with open(trace_path) as f:
            for line in f:
                obj = json.loads(line)
                if obj["type"] != "step":
                    continue

                step = obj["step"]
                category_total_tokens[label] += 1
                total_tokens += 1

                # Count top-1 expert per layer (simplification)
                for experts, probs in zip(step["topk_experts"], step["topk_probs"]):
                    top1_idx = int(np.argmax(probs))
                    expert_id = experts[top1_idx]
                    category_counts[label][expert_id] += 1
                    overall_counts[expert_id] += 1

    # Compute specialization index for each expert
    results = []
    for expert_id in range(num_experts):
        category_scores = {}

        for cat in unique_categories:
            # P(expert | category)
            p_expert_given_cat = (
                category_counts[cat][expert_id] / category_total_tokens[cat]
                if category_total_tokens[cat] > 0
                else 0
            )

            # P(expert) - marginal probability
            p_expert = overall_counts[expert_id] / total_tokens if total_tokens > 0 else 0

            # Specialization index
            if p_expert > 0:
                spec_index = p_expert_given_cat / p_expert
            else:
                spec_index = 0.0

            category_scores[cat] = spec_index

        # Find max specialization
        max_cat = max(category_scores.keys(), key=lambda k: category_scores[k])
        max_score = category_scores[max_cat]

        results.append(
            ExpertSpecializationIndex(
                expert_id=expert_id,
                category_scores=category_scores,
                max_category=max_cat,
                max_score=max_score,
            )
        )

    return results


def analyze_specialization(
    trace_paths: List[Path], labels: List[str], threshold: float = 1.5
) -> Dict:
    """Analyze expert specialization across categories.

    Args:
        trace_paths: List of trace files
        labels: Category labels
        threshold: Specialization threshold (default 1.5x over-representation)

    Returns:
        Dictionary with analysis results
    """
    indices = compute_expert_specialization_index(trace_paths, labels)

    # Count specialists per category
    unique_categories = list(set(labels))
    specialists_per_category = {cat: [] for cat in unique_categories}

    for idx in indices:
        for cat, score in idx.category_scores.items():
            if score >= threshold:
                specialists_per_category[cat].append({"expert_id": idx.expert_id, "score": score})

    # Sort by score
    for cat in specialists_per_category:
        specialists_per_category[cat].sort(key=lambda x: x["score"], reverse=True)

    # Find top specialists overall
    top_specialists = sorted(indices, key=lambda x: x.max_score, reverse=True)[:10]

    return {
        "num_experts": len(indices),
        "categories": unique_categories,
        "specialists_per_category": specialists_per_category,
        "top_specialists": [
            {
                "expert_id": s.expert_id,
                "max_category": s.max_category,
                "max_score": s.max_score,
                "all_scores": s.category_scores,
            }
            for s in top_specialists
        ],
        "threshold": threshold,
        "interpretation": {
            "score_1.0": "No specialization (occurs at baseline rate)",
            "score_1.5": f"Moderate specialization (1.5x over-representation, threshold={threshold})",
            "score_2.0": "Strong specialization (2x over-representation)",
            "note": "Higher scores suggest but do NOT prove semantic specialization",
        },
    }
