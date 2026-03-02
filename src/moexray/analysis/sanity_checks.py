"""Sanity check analyses for MoE routing clustering.

Validates that clustering is real (not due to confounds):
1. Token-type stratification - Is clustering syntax or semantic?
2. Prompt vs generation comparison - Which tokens drive clustering?
3. Layer-wise separability - Which layers show strongest clustering?
4. Length control - Are categories balanced in token count?
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats


def load_traces_with_metadata(traces_dir: Path) -> List[Dict]:
    """Load all trace files with their metadata."""
    traces = []
    trace_files = sorted(traces_dir.glob("*.jsonl"))

    for trace_file in trace_files:
        parts = trace_file.stem.split("__")
        if len(parts) == 2:
            category, prompt_id = parts
        else:
            category = "unknown"
            prompt_id = trace_file.stem

        # Load trace
        steps = []
        meta = None
        with open(trace_file) as f:
            for line in f:
                obj = json.loads(line)
                if obj["type"] == "meta":
                    meta = obj["meta"]
                elif obj["type"] == "step":
                    steps.append(obj["step"])

        traces.append(
            {
                "file": trace_file,
                "category": category,
                "prompt_id": prompt_id,
                "meta": meta,
                "steps": steps,
                "num_tokens": len(steps),
            }
        )

    return traces


def analyze_token_length_balance(traces: List[Dict]) -> Dict:
    """Check if categories differ systematically in token count."""
    from collections import defaultdict

    cat_lengths = defaultdict(list)
    for trace in traces:
        cat_lengths[trace["category"]].append(trace["num_tokens"])

    results = {}
    for cat, lengths in cat_lengths.items():
        results[cat] = {
            "mean": float(np.mean(lengths)),
            "std": float(np.std(lengths)),
            "min": int(np.min(lengths)),
            "max": int(np.max(lengths)),
            "median": float(np.median(lengths)),
            "n": len(lengths),
        }

    # ANOVA test for length differences
    all_lengths = [cat_lengths[cat] for cat in cat_lengths.keys()]
    if len(all_lengths) >= 2:
        f_stat, p_value = stats.f_oneway(*all_lengths)
        results["anova"] = {
            "f_statistic": float(f_stat),
            "p_value": float(p_value),
            "significant_difference": bool(p_value < 0.05),
        }

    results["categories"] = list(cat_lengths.keys())
    return results


def compute_split_signature_for_trace(
    trace: Dict, step_type: str = None, token_filter: callable = None
) -> np.ndarray:
    """Compute signature for a trace with filtering."""
    meta = trace["meta"]
    if meta is None:
        raise ValueError(f"No metadata in trace {trace['file']}")

    num_layers = meta["num_layers"]
    num_experts = meta["num_experts"]

    # Initialize frequency counts
    frequencies = np.zeros((num_layers, num_experts))
    token_count = 0

    for step in trace["steps"]:
        # Filter by step type
        if step_type and step["step_type"] != step_type:
            continue

        # Filter by token
        if token_filter and not token_filter(step["token_str"]):
            continue

        token_count += 1

        # Count expert appearances per layer
        for layer_idx, experts in enumerate(step["topk_experts"]):
            for expert_id in experts:
                frequencies[layer_idx, expert_id] += 1

    # Flatten and normalize
    signature = frequencies.flatten()
    norm = np.linalg.norm(signature)
    if norm > 0:
        signature = signature / norm

    return signature, token_count


def analyze_token_type_stratification(traces: List[Dict]) -> Dict:
    """Compute signatures stratified by token type."""
    import re

    def is_alphabetic(token: str) -> bool:
        return bool(re.search(r"[a-zA-Z]", token))

    def is_numeric(token: str) -> bool:
        return bool(re.search(r"\d", token))

    def is_punctuation(token: str) -> bool:
        return bool(re.match(r"^[^a-zA-Z0-9\s]+$", token))

    def is_code_symbol(token: str) -> bool:
        code_chars = set("{}[]()<>=+-*/|&^%~!@#$;:.,\\`'\"_")
        return any(c in code_chars for c in token) and not token.isalnum()

    results = {}

    for token_type, filter_fn in [
        ("alphabetic", is_alphabetic),
        ("numeric", is_numeric),
        ("punctuation", is_punctuation),
        ("code_symbols", is_code_symbol),
    ]:
        print(f"  Analyzing {token_type} tokens...")

        # Compute signatures for all traces
        signatures = []
        categories = []
        token_counts = []

        for trace in traces:
            sig, count = compute_split_signature_for_trace(trace, token_filter=filter_fn)
            if count > 0:  # Only include if tokens of this type exist
                signatures.append(sig)
                categories.append(trace["category"])
                token_counts.append(count)

        if len(signatures) < 2:
            results[token_type] = {
                "error": f"Insufficient traces with {token_type} tokens",
                "n_traces": len(signatures),
            }
            continue

        # Compute similarity matrix
        N = len(signatures)
        sim_matrix = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                if i == j:
                    sim_matrix[i, j] = 1.0
                elif i < j:
                    sim = np.dot(signatures[i], signatures[j]) / (
                        np.linalg.norm(signatures[i]) * np.linalg.norm(signatures[j]) + 1e-10
                    )
                    sim_matrix[i, j] = sim
                    sim_matrix[j, i] = sim

        # Compute within/across stats
        within_sims = []
        across_sims = []

        for i in range(N):
            for j in range(i + 1, N):
                sim = sim_matrix[i, j]
                if categories[i] == categories[j]:
                    within_sims.append(sim)
                else:
                    across_sims.append(sim)

        within_sims = np.array(within_sims)
        across_sims = np.array(across_sims)

        # Statistical test
        if len(within_sims) > 0 and len(across_sims) > 0:
            t_stat, p_value = stats.ttest_ind(within_sims, across_sims)

            # Cohen's d
            pooled_std = np.sqrt(
                (
                    (len(within_sims) - 1) * np.var(within_sims, ddof=1)
                    + (len(across_sims) - 1) * np.var(across_sims, ddof=1)
                )
                / (len(within_sims) + len(across_sims) - 2)
            )
            cohens_d = (np.mean(within_sims) - np.mean(across_sims)) / (pooled_std + 1e-10)
        else:
            t_stat, p_value, cohens_d = 0, 1.0, 0

        results[token_type] = {
            "n_traces": N,
            "avg_token_count": float(np.mean(token_counts)),
            "within": {
                "mean": float(np.mean(within_sims)) if len(within_sims) > 0 else 0,
                "std": float(np.std(within_sims)) if len(within_sims) > 0 else 0,
                "n": len(within_sims),
            },
            "across": {
                "mean": float(np.mean(across_sims)) if len(across_sims) > 0 else 0,
                "std": float(np.std(across_sims)) if len(across_sims) > 0 else 0,
                "n": len(across_sims),
            },
            "difference": float(np.mean(within_sims) - np.mean(across_sims))
            if len(within_sims) > 0 and len(across_sims) > 0
            else 0,
            "t_test": {"statistic": float(t_stat), "p_value": float(p_value)},
            "cohens_d": float(cohens_d),
            "significant": p_value < 0.05,
        }

    return results


def analyze_prompt_vs_generation(traces: List[Dict]) -> Dict:
    """Compare clustering on prompt-only vs generation-only tokens."""
    results = {}

    for step_type, label in [("prompt", "Prompt-Only"), ("gen", "Generation-Only")]:
        print(f"  Analyzing {label} tokens...")

        # Compute signatures
        signatures = []
        categories = []
        token_counts = []

        for trace in traces:
            sig, count = compute_split_signature_for_trace(trace, step_type=step_type)
            if count > 0:
                signatures.append(sig)
                categories.append(trace["category"])
                token_counts.append(count)

        if len(signatures) < 2:
            results[step_type] = {
                "error": f"Insufficient traces with {step_type} tokens",
                "n_traces": len(signatures),
            }
            continue

        # Compute similarity matrix
        N = len(signatures)
        sim_matrix = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                if i == j:
                    sim_matrix[i, j] = 1.0
                elif i < j:
                    sim = np.dot(signatures[i], signatures[j]) / (
                        np.linalg.norm(signatures[i]) * np.linalg.norm(signatures[j]) + 1e-10
                    )
                    sim_matrix[i, j] = sim
                    sim_matrix[j, i] = sim

        # Compute within/across stats
        within_sims = []
        across_sims = []

        for i in range(N):
            for j in range(i + 1, N):
                sim = sim_matrix[i, j]
                if categories[i] == categories[j]:
                    within_sims.append(sim)
                else:
                    across_sims.append(sim)

        within_sims = np.array(within_sims)
        across_sims = np.array(across_sims)

        # Statistical test
        if len(within_sims) > 0 and len(across_sims) > 0:
            t_stat, p_value = stats.ttest_ind(within_sims, across_sims)

            pooled_std = np.sqrt(
                (
                    (len(within_sims) - 1) * np.var(within_sims, ddof=1)
                    + (len(across_sims) - 1) * np.var(across_sims, ddof=1)
                )
                / (len(within_sims) + len(across_sims) - 2)
            )
            cohens_d = (np.mean(within_sims) - np.mean(across_sims)) / (pooled_std + 1e-10)
        else:
            t_stat, p_value, cohens_d = 0, 1.0, 0

        results[step_type] = {
            "n_traces": N,
            "avg_token_count": float(np.mean(token_counts)),
            "within": {
                "mean": float(np.mean(within_sims)) if len(within_sims) > 0 else 0,
                "std": float(np.std(within_sims)) if len(within_sims) > 0 else 0,
                "n": len(within_sims),
            },
            "across": {
                "mean": float(np.mean(across_sims)) if len(across_sims) > 0 else 0,
                "std": float(np.std(across_sims)) if len(across_sims) > 0 else 0,
                "n": len(across_sims),
            },
            "difference": float(np.mean(within_sims) - np.mean(across_sims))
            if len(within_sims) > 0 and len(across_sims) > 0
            else 0,
            "t_test": {"statistic": float(t_stat), "p_value": float(p_value)},
            "cohens_d": float(cohens_d),
            "significant": p_value < 0.05,
        }

    return results


def analyze_layer_wise_separability(traces: List[Dict]) -> Dict:
    """Analyze which layers show strongest category separation."""
    # Get dimensions
    meta = traces[0]["meta"]
    num_layers = meta["num_layers"]
    num_experts = meta["num_experts"]

    # Collect per-layer signatures for each trace
    layer_signatures = []  # List of (num_traces, num_layers, num_experts)
    categories = []

    for trace in traces:
        categories.append(trace["category"])

        # Compute per-layer frequencies
        frequencies = np.zeros((num_layers, num_experts))

        for step in trace["steps"]:
            for layer_idx, experts in enumerate(step["topk_experts"]):
                for expert_id in experts:
                    frequencies[layer_idx, expert_id] += 1

        # Normalize per layer
        for layer_idx in range(num_layers):
            norm = np.linalg.norm(frequencies[layer_idx])
            if norm > 0:
                frequencies[layer_idx] = frequencies[layer_idx] / norm

        layer_signatures.append(frequencies)

    # Stack: (num_traces, num_layers, num_experts)
    all_sigs = np.stack(layer_signatures)
    N, L, E = all_sigs.shape

    # Compute separability for each layer
    layer_stats = []
    for layer_idx in range(L):
        layer_vecs = all_sigs[:, layer_idx, :]  # (N, E)

        # Compute within vs across similarities
        within_sims = []
        across_sims = []

        for i in range(N):
            for j in range(i + 1, N):
                sim = np.dot(layer_vecs[i], layer_vecs[j]) / (
                    np.linalg.norm(layer_vecs[i]) * np.linalg.norm(layer_vecs[j]) + 1e-10
                )
                if categories[i] == categories[j]:
                    within_sims.append(sim)
                else:
                    across_sims.append(sim)

        within_sims = np.array(within_sims)
        across_sims = np.array(across_sims)

        # Compute Cohen's d
        if len(within_sims) > 0 and len(across_sims) > 0:
            pooled_std = np.sqrt(
                (
                    (len(within_sims) - 1) * np.var(within_sims, ddof=1)
                    + (len(across_sims) - 1) * np.var(across_sims, ddof=1)
                )
                / (len(within_sims) + len(across_sims) - 2)
            )
            cohens_d = (np.mean(within_sims) - np.mean(across_sims)) / (pooled_std + 1e-10)
            separation = np.mean(within_sims) - np.mean(across_sims)
        else:
            cohens_d = 0
            separation = 0

        layer_stats.append(
            {
                "layer": layer_idx,
                "within_mean": float(np.mean(within_sims)) if len(within_sims) > 0 else 0,
                "across_mean": float(np.mean(across_sims)) if len(across_sims) > 0 else 0,
                "separation": float(separation),
                "cohens_d": float(cohens_d),
            }
        )

    return {
        "layer_stats": layer_stats,
        "num_layers": L,
        "num_categories": len(set(categories)),
    }


def generate_sanity_check_visualizations(
    token_type_results: Dict,
    prompt_gen_results: Dict,
    layer_results: Dict,
    output_dir: Path,
):
    """Generate visualization plots for sanity checks."""

    # 1. Token type comparison
    fig1 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Cohen's d by Token Type", "Within/Across Similarity by Token Type"),
    )

    token_types = [k for k in token_type_results.keys() if k not in ["categories", "anova"]]
    valid_types = [t for t in token_types if "cohens_d" in token_type_results[t]]

    if valid_types:
        cohens_ds = [token_type_results[t]["cohens_d"] for t in valid_types]
        within_means = [token_type_results[t]["within"]["mean"] for t in valid_types]
        across_means = [token_type_results[t]["across"]["mean"] for t in valid_types]

        # Cohen's d
        fig1.add_trace(
            go.Bar(x=valid_types, y=cohens_ds, name="Cohen's d", marker_color="steelblue"),
            row=1,
            col=1,
        )
        fig1.add_hline(
            y=0.8,
            line_dash="dash",
            line_color="red",
            row=1,
            col=1,
            annotation_text="Large effect threshold",
        )

        # Within vs Across
        fig1.add_trace(
            go.Bar(x=valid_types, y=within_means, name="Within", marker_color="green"),
            row=1,
            col=2,
        )
        fig1.add_trace(
            go.Bar(x=valid_types, y=across_means, name="Across", marker_color="orange"),
            row=1,
            col=2,
        )

    fig1.update_layout(height=400, title_text="Token Type Stratification Analysis")
    fig1.write_html(output_dir / "sanity_token_types.html")

    # 2. Prompt vs Generation
    fig2 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Cohen's d: Prompt vs Generation", "Within/Across Comparison"),
    )

    if "prompt" in prompt_gen_results and "gen" in prompt_gen_results:
        for key, label, color in [("prompt", "Prompt", "blue"), ("gen", "Generation", "purple")]:
            if "cohens_d" in prompt_gen_results[key]:
                fig2.add_trace(
                    go.Bar(
                        x=[label],
                        y=[prompt_gen_results[key]["cohens_d"]],
                        name=label,
                        marker_color=color,
                        showlegend=False,
                    ),
                    row=1,
                    col=1,
                )
                fig2.add_trace(
                    go.Bar(
                        x=[label],
                        y=[prompt_gen_results[key]["within"]["mean"]],
                        name=f"{label} Within",
                        marker_color="green",
                        showlegend=(key == "prompt"),
                    ),
                    row=1,
                    col=2,
                )
                fig2.add_trace(
                    go.Bar(
                        x=[label],
                        y=[prompt_gen_results[key]["across"]["mean"]],
                        name=f"{label} Across",
                        marker_color="orange",
                        showlegend=(key == "prompt"),
                    ),
                    row=1,
                    col=2,
                )

    fig2.update_layout(height=400, title_text="Prompt vs Generation Comparison")
    fig2.write_html(output_dir / "sanity_prompt_vs_gen.html")

    # 3. Layer-wise separability
    layer_stats = layer_results.get("layer_stats", [])
    if layer_stats:
        layers = [s["layer"] for s in layer_stats]
        separations = [s["separation"] for s in layer_stats]
        cohens_ds = [s["cohens_d"] for s in layer_stats]

        fig3 = make_subplots(
            rows=2,
            cols=1,
            subplot_titles=("Category Separation by Layer", "Cohen's d by Layer"),
            vertical_spacing=0.15,
        )

        fig3.add_trace(
            go.Scatter(
                x=layers,
                y=separations,
                mode="lines+markers",
                name="Separation",
                marker=dict(size=8),
                line=dict(width=2),
            ),
            row=1,
            col=1,
        )
        fig3.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)

        fig3.add_trace(
            go.Scatter(
                x=layers,
                y=cohens_ds,
                mode="lines+markers",
                name="Cohen's d",
                marker=dict(size=8),
                line=dict(width=2),
                line_color="red",
            ),
            row=2,
            col=1,
        )
        fig3.add_hline(
            y=0.8, line_dash="dash", line_color="red", row=2, col=1, annotation_text="Large effect"
        )

        fig3.update_xaxes(title_text="Layer", row=2, col=1)
        fig3.update_yaxes(title_text="Separation (within - across)", row=1, col=1)
        fig3.update_yaxes(title_text="Cohen's d", row=2, col=1)

        fig3.update_layout(height=600, title_text="Layer-wise Category Separability")
        fig3.write_html(output_dir / "sanity_layer_wise.html")


def convert_numpy_types(obj):
    """Recursively convert numpy types to Python native types."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(v) for v in obj]
    return obj


def run_all_sanity_checks(traces_dir: Path, output_dir: Path):
    """Run all sanity check analyses."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading traces...")
    traces = load_traces_with_metadata(traces_dir)
    print(f"Loaded {len(traces)} traces")

    # 1. Token length balance
    print("\n1. Checking token length balance...")
    length_stats = analyze_token_length_balance(traces)

    # 2. Token type stratification
    print("\n2. Analyzing token type stratification...")
    token_type_results = analyze_token_type_stratification(traces)

    # 3. Prompt vs Generation
    print("\n3. Comparing prompt vs generation tokens...")
    prompt_gen_results = analyze_prompt_vs_generation(traces)

    # 4. Layer-wise separability
    print("\n4. Analyzing layer-wise separability...")
    layer_results = analyze_layer_wise_separability(traces)

    # Generate visualizations
    print("\n5. Generating visualizations...")
    generate_sanity_check_visualizations(
        token_type_results, prompt_gen_results, layer_results, output_dir
    )

    # Compile results
    all_results = {
        "token_length_balance": length_stats,
        "token_type_stratification": token_type_results,
        "prompt_vs_generation": prompt_gen_results,
        "layer_wise_separability": layer_results,
    }

    # Convert numpy types and save results
    all_results = convert_numpy_types(all_results)
    with open(output_dir / "sanity_checks.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("SANITY CHECK RESULTS SUMMARY")
    print("=" * 60)

    print("\n1. Token Length Balance:")
    for cat in length_stats.get("categories", []):
        stats_dict = length_stats[cat]
        print(f"   {cat:12s}: {stats_dict['mean']:.1f} ± {stats_dict['std']:.1f} tokens")
    if "anova" in length_stats:
        print(f"   ANOVA p-value: {length_stats['anova']['p_value']:.4f}")
        print(f"   Significant difference: {length_stats['anova']['significant_difference']}")

    print("\n2. Token Type Stratification (Cohen's d):")
    for token_type in ["alphabetic", "numeric", "punctuation", "code_symbols"]:
        if token_type in token_type_results and "cohens_d" in token_type_results[token_type]:
            d = token_type_results[token_type]["cohens_d"]
            sig = "✓" if token_type_results[token_type]["significant"] else "✗"
            print(f"   {token_type:15s}: d={d:.3f} {sig}")

    print("\n3. Prompt vs Generation (Cohen's d):")
    for key, label in [("prompt", "Prompt-Only"), ("gen", "Generation-Only")]:
        if key in prompt_gen_results and "cohens_d" in prompt_gen_results[key]:
            d = prompt_gen_results[key]["cohens_d"]
            sig = "✓" if prompt_gen_results[key]["significant"] else "✗"
            print(f"   {label:18s}: d={d:.3f} {sig}")

    print("\n4. Layer-wise Separability (Top 3 layers by Cohen's d):")
    layer_stats = layer_results.get("layer_stats", [])
    sorted_layers = sorted(layer_stats, key=lambda x: x["cohens_d"], reverse=True)[:3]
    for s in sorted_layers:
        print(f"   Layer {s['layer']:2d}: d={s['cohens_d']:.3f}, separation={s['separation']:.3f}")

    print("\n" + "=" * 60)
    print(f"Results saved to {output_dir}/sanity_checks.json")
    print(f"Visualizations saved to {output_dir}/sanity_*.html")
    print("=" * 60)

    return all_results


if __name__ == "__main__":
    import sys

    traces_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("traces_80")
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("reports_80")

    run_all_sanity_checks(traces_dir, output_dir)
