"""Analysis suite for routing experiment results.

Computes similarity matrix, hypothesis tests, and layer contributions
from a collection of traces.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.spatial.distance import jensenshannon
from scipy import stats


def load_signature(trace_path: Path) -> np.ndarray:
    """Load routing signature from trace file."""
    from ..core.routing_metrics import compute_routing_signature

    sig = compute_routing_signature(trace_path, normalize=True)
    return sig.vector


def compute_similarity_matrix(traces_dir: Path) -> Tuple[np.ndarray, List[str], List[str]]:
    """Compute 80x80 similarity matrix from all traces.

    Returns:
        similarity_matrix: (N, N) array of cosine similarities
        trace_labels: List of trace identifiers
        categories: List of category for each trace
    """
    # Find all trace files
    trace_files = sorted(traces_dir.glob("*.jsonl"))

    # Extract categories and labels
    trace_labels = []
    categories = []
    signatures = []

    for trace_file in trace_files:
        # Parse filename: category__prompt_id.jsonl
        parts = trace_file.stem.split("__")
        if len(parts) == 2:
            category, prompt_id = parts
        else:
            category = "unknown"
            prompt_id = trace_file.stem

        trace_labels.append(f"{category}/{prompt_id}")
        categories.append(category)

        # Load signature
        sig = load_signature(trace_file)
        signatures.append(sig)

    N = len(signatures)
    similarity_matrix = np.zeros((N, N))

    # Compute pairwise cosine similarity
    for i in range(N):
        for j in range(N):
            if i == j:
                similarity_matrix[i, j] = 1.0
            elif i < j:
                # Cosine similarity
                sim = np.dot(signatures[i], signatures[j]) / (
                    np.linalg.norm(signatures[i]) * np.linalg.norm(signatures[j]) + 1e-10
                )
                similarity_matrix[i, j] = sim
                similarity_matrix[j, i] = sim

    return similarity_matrix, trace_labels, categories


def compute_statistical_test(within_sims: np.ndarray, across_sims: np.ndarray) -> Dict:
    """Compute t-test, Cohen's d, and permutation test."""
    # T-test
    t_stat, p_value = stats.ttest_ind(within_sims, across_sims)

    # Effect size (Cohen's d)
    pooled_std = np.sqrt(
        (
            (len(within_sims) - 1) * np.var(within_sims, ddof=1)
            + (len(across_sims) - 1) * np.var(across_sims, ddof=1)
        )
        / (len(within_sims) + len(across_sims) - 2)
    )
    cohens_d = (np.mean(within_sims) - np.mean(across_sims)) / (pooled_std + 1e-10)

    # Permutation test
    observed_diff = np.mean(within_sims) - np.mean(across_sims)
    all_sims = np.concatenate([within_sims, across_sims])
    n_within = len(within_sims)

    perm_diffs = []
    for _ in range(1000):
        np.random.shuffle(all_sims)
        perm_within = all_sims[:n_within]
        perm_across = all_sims[n_within:]
        perm_diffs.append(np.mean(perm_within) - np.mean(perm_across))

    perm_p_value = np.mean(np.abs(perm_diffs) >= np.abs(observed_diff))

    return {
        "within": {
            "mean": float(np.mean(within_sims)),
            "std": float(np.std(within_sims)),
            "median": float(np.median(within_sims)),
            "n": len(within_sims),
        },
        "across": {
            "mean": float(np.mean(across_sims)),
            "std": float(np.std(across_sims)),
            "median": float(np.median(across_sims)),
            "n": len(across_sims),
        },
        "difference": float(observed_diff),
        "t_test": {"statistic": float(t_stat), "p_value": float(p_value)},
        "cohens_d": float(cohens_d),
        "permutation_test": {"p_value": float(perm_p_value)},
    }


def compute_within_across_stats(similarity_matrix: np.ndarray, categories: List[str]) -> Dict:
    """Compute within-category vs across-category statistics."""
    N = len(categories)
    unique_cats = list(set(categories))

    within_sims = []
    across_sims = []

    for i in range(N):
        for j in range(i + 1, N):
            sim = similarity_matrix[i, j]
            if categories[i] == categories[j]:
                within_sims.append(sim)
            else:
                across_sims.append(sim)

    within_sims = np.array(within_sims)
    across_sims = np.array(across_sims)

    results = compute_statistical_test(within_sims, across_sims)
    results["unique_categories"] = unique_cats
    return results


def compute_layer_contributions(traces_dir: Path) -> Dict:
    """Analyze which layers contribute most to separability."""
    from ..core.routing_metrics import compute_routing_signature

    trace_files = sorted(traces_dir.glob("*.jsonl"))
    categories = []
    layer_signatures = []  # List of (num_traces, num_layers, num_experts)

    for trace_file in trace_files:
        parts = trace_file.stem.split("__")
        category = parts[0] if len(parts) == 2 else "unknown"
        categories.append(category)

        # Load per-layer signature
        sig_obj = compute_routing_signature(trace_file, normalize=True)
        num_layers = sig_obj.num_layers
        num_experts = sig_obj.num_experts

        # Reshape signature back to (num_layers, num_experts)
        layer_sig = sig_obj.vector.reshape(num_layers, num_experts)
        layer_signatures.append(layer_sig)

    # Stack: (num_traces, num_layers, num_experts)
    all_sigs = np.stack(layer_signatures)
    N, L, E = all_sigs.shape

    unique_cats = list(set(categories))
    cat_indices = {cat: [i for i, c in enumerate(categories) if c == cat] for cat in unique_cats}

    layer_stats = []
    for layer_idx in range(L):
        layer_vecs = all_sigs[:, layer_idx, :]  # (N, E)

        # Compute within vs across for this layer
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

        layer_stats.append(
            {
                "layer": layer_idx,
                "within_mean": float(np.mean(within_sims)),
                "across_mean": float(np.mean(across_sims)),
                "separation": float(np.mean(within_sims) - np.mean(across_sims)),
            }
        )

    return {
        "layer_stats": layer_stats,
        "num_layers": L,
        "num_categories": len(unique_cats),
    }


def generate_heatmap(
    similarity_matrix: np.ndarray, labels: List[str], categories: List[str], output_path: Path
):
    """Generate similarity heatmap sorted by category."""
    # Sort by category
    unique_cats = sorted(set(categories))
    cat_order = {cat: i for i, cat in enumerate(unique_cats)}
    sorted_indices = sorted(range(len(categories)), key=lambda i: (cat_order[categories[i]], i))

    sorted_matrix = similarity_matrix[sorted_indices][:, sorted_indices]
    sorted_labels = [labels[i] for i in sorted_indices]
    sorted_cats = [categories[i] for i in sorted_indices]

    # Create figure
    fig = px.imshow(
        sorted_matrix,
        labels=dict(x="Trace", y="Trace", color="Cosine Similarity"),
        x=sorted_labels,
        y=sorted_labels,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )

    # Add category boundaries
    cat_positions = []
    current_cat = sorted_cats[0]
    for i, cat in enumerate(sorted_cats):
        if cat != current_cat:
            cat_positions.append(i)
            current_cat = cat

    for pos in cat_positions:
        fig.add_vline(x=pos - 0.5, line_dash="dash", line_color="black")
        fig.add_hline(y=pos - 0.5, line_dash="dash", line_color="black")

    fig.update_layout(
        title="Routing Signature Similarity Matrix (sorted by category)",
        width=1000,
        height=1000,
    )

    fig.write_html(output_path / "similarity_heatmap.html")
    fig.write_image(output_path / "similarity_heatmap.png", scale=2)


def generate_report(stats: Dict, layer_stats: Dict, output_dir: Path):
    """Generate HTML report with all findings."""

    # Compute effect description
    d = abs(stats["cohens_d"])
    if d < 0.2:
        effect_desc = "Negligible effect"
    elif d < 0.5:
        effect_desc = "Small effect (0.2 < d < 0.5)"
    elif d < 0.8:
        effect_desc = "Medium effect (0.5 < d < 0.8)"
    else:
        effect_desc = "Large effect (d > 0.8)"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>MoE Routing Analysis Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            h1 {{ color: #333; }}
            h2 {{ color: #666; margin-top: 30px; }}
            table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
            th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
            th {{ background-color: #4CAF50; color: white; }}
            tr:nth-child(even) {{ background-color: #f2f2f2; }}
            .highlight {{ background-color: #ffeb3b; padding: 2px 5px; }}
            .metric {{ font-size: 1.2em; font-weight: bold; }}
        </style>
    </head>
    <body>
        <h1>MoE Routing Signature Analysis</h1>
        
        <h2>Summary Statistics</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Within-Category</th>
                <th>Across-Category</th>
                <th>Difference</th>
            </tr>
            <tr>
                <td>Mean Similarity</td>
                <td class="metric">{stats["within"]["mean"]:.4f}</td>
                <td class="metric">{stats["across"]["mean"]:.4f}</td>
                <td class="highlight">{stats["difference"]:.4f}</td>
            </tr>
            <tr>
                <td>Std Dev</td>
                <td>{stats["within"]["std"]:.4f}</td>
                <td>{stats["across"]["std"]:.4f}</td>
                <td>-</td>
            </tr>
            <tr>
                <td>Median</td>
                <td>{stats["within"]["median"]:.4f}</td>
                <td>{stats["across"]["median"]:.4f}</td>
                <td>-</td>
            </tr>
            <tr>
                <td>Sample Size</td>
                <td>{stats["within"]["n"]}</td>
                <td>{stats["across"]["n"]}</td>
                <td>-</td>
            </tr>
        </table>
        
        <h2>Hypothesis Tests</h2>
        <table>
            <tr>
                <th>Test</th>
                <th>Statistic</th>
                <th>P-Value</th>
                <th>Significant (α=0.05)</th>
            </tr>
            <tr>
                <td>T-Test</td>
                <td>{stats["t_test"]["statistic"]:.4f}</td>
                <td>{stats["t_test"]["p_value"]:.6f}</td>
                <td>{"✓ YES" if stats["t_test"]["p_value"] < 0.05 else "✗ NO"}</td>
            </tr>
            <tr>
                <td>Permutation Test</td>
                <td>-</td>
                <td>{stats["permutation_test"]["p_value"]:.6f}</td>
                <td>{"✓ YES" if stats["permutation_test"]["p_value"] < 0.05 else "✗ NO"}</td>
            </tr>
            <tr>
                <td>Effect Size (Cohen's d)</td>
                <td colspan="3" class="metric">{stats["cohens_d"]:.4f}</td>
            </tr>
        </table>
        
        <h2>Interpretation</h2>
        <p>
            <strong>Cohen's d = {stats["cohens_d"]:.4f}:</strong>
            {effect_desc}
        </p>
        <p>
            The routing signatures show 
            {"<strong>significant clustering by category</strong>" if stats["permutation_test"]["p_value"] < 0.05 else "<strong>no significant clustering</strong>"}.
            This suggests that {"semantic category affects routing patterns" if stats["permutation_test"]["p_value"] < 0.05 else "routing is dominated by load balancing rather than semantic specialization"}.
        </p>
        
        <h2>Categories Analyzed</h2>
        <ul>
            {"".join(f"<li>{cat}</li>" for cat in stats["unique_categories"])}
        </ul>
        
        <h2>Visualizations</h2>
        <p>See attached files:</p>
        <ul>
            <li><a href="similarity_heatmap.html">Similarity Heatmap (interactive)</a></li>
            <li><a href="similarity_heatmap.png">Similarity Heatmap (PNG)</a></li>
            <li><a href="stats.json">Raw Statistics (JSON)</a></li>
        </ul>
        
        <h2>Methodology Notes</h2>
        <p>
            <strong>Routing Signature:</strong> 1024-dimensional vector (16 layers × 64 experts) representing
            expert usage frequencies. Normalized to unit L2 norm.
        </p>
        <p>
            <strong>Similarity Metric:</strong> Cosine similarity between signatures.
            1.0 = identical routing patterns, 0.0 = orthogonal patterns.
        </p>
        <p>
            <strong>Within vs Across:</strong> Within-category similarities compare prompts in the same
            category (e.g., code vs code). Across-category similarities compare different categories
            (e.g., code vs math).
        </p>
        <p>
            <strong>Statistical Tests:</strong> T-test compares means of within/across distributions.
            Permutation test (1000 iterations) provides non-parametric p-value.
            Cohen's d measures effect size (practical significance).
        </p>
        
        <h2>Limitations</h2>
        <p>
            1. <strong>Correlation ≠ Causation:</strong> Clustering does not prove experts "handle" specific tasks.
               Could be due to load balancing, token frequency, or initialization.
        </p>
        <p>
            2. <strong>Top-k Only:</strong> Analysis uses only top-8 experts per token, not full 64-way distribution.
        </p>
        <p>
            3. <strong>Single Model:</strong> Results specific to OLMoE-1B-7B with 4-bit quantization.
        </p>
        <p>
            4. <strong>Prompt Variance:</strong> Small sample size (8 traces) limits statistical power.
        </p>
    </body>
    </html>
    """

    with open(output_dir / "report.html", "w") as f:
        f.write(html)


def analyze_traces(traces_dir: Path, output_dir: Path):
    """Main analysis pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading traces and computing signatures...")
    sim_matrix, labels, categories = compute_similarity_matrix(traces_dir)

    print(f"Computing within/across statistics for {len(categories)} traces...")
    stats = compute_within_across_stats(sim_matrix, categories)

    print("Analyzing layer contributions...")
    layer_stats = compute_layer_contributions(traces_dir)

    print("Generating visualizations...")
    generate_heatmap(sim_matrix, labels, categories, output_dir)

    print("Generating report...")
    generate_report(stats, layer_stats, output_dir)

    # Save raw stats
    with open(output_dir / "stats.json", "w") as f:
        json.dump({"signature_stats": stats, "layer_stats": layer_stats}, f, indent=2)

    print(f"\nAnalysis complete! Report saved to {output_dir}/report.html")
    print(f"\nKey Findings:")
    print(
        f"  Within-category similarity: {stats['within']['mean']:.4f} ± {stats['within']['std']:.4f}"
    )
    print(
        f"  Across-category similarity: {stats['across']['mean']:.4f} ± {stats['across']['std']:.4f}"
    )
    print(f"  Difference: {stats['difference']:.4f}")
    print(f"  Cohen's d: {stats['cohens_d']:.4f}")
    print(f"  Permutation p-value: {stats['permutation_test']['p_value']:.6f}")
    print(f"  Significant: {'YES' if stats['permutation_test']['p_value'] < 0.05 else 'NO'}")


if __name__ == "__main__":
    import sys

    traces_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("traces_analysis")
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("reports")
    analyze_traces(traces_dir, output_dir)
