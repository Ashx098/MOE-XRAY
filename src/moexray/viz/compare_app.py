"""Streamlit app for comparing two MoE routing traces."""

import json
import os
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def load_trace(path: Path):
    """Load trace.jsonl and return meta + steps."""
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


def compute_expert_counts(steps, num_layers, num_experts):
    """Count expert appearances per layer."""
    counts = np.zeros((num_layers, num_experts), dtype=int)
    for step in steps:
        for layer_idx, experts in enumerate(step["topk_experts"]):
            for exp in experts:
                counts[layer_idx, exp] += 1
    return counts


def compute_layer_cosine_similarity(a, b):
    """Compute per-layer cosine similarity between two expert count matrices."""
    a_norm = a / (a.sum(axis=1, keepdims=True) + 1e-9)
    b_norm = b / (b.sum(axis=1, keepdims=True) + 1e-9)

    sims = []
    for li in range(a.shape[0]):
        sim = np.dot(a_norm[li], b_norm[li]) / (
            np.linalg.norm(a_norm[li]) * np.linalg.norm(b_norm[li]) + 1e-9
        )
        sims.append(sim)
    return np.array(sims)


def compute_jaccard_overlap(a, b):
    """Compute Jaccard overlap of expert usage."""
    a_used = set(zip(*np.where(a > 0)))
    b_used = set(zip(*np.where(b > 0)))
    if len(a_used | b_used) == 0:
        return 0.0
    return len(a_used & b_used) / len(a_used | b_used)


def bootstrap_cosine_similarity(a, b, n_bootstrap=1000, ci=0.95):
    """
    Bootstrap confidence interval for mean cosine similarity.

    Returns:
        dict with 'mean', 'ci_low', 'ci_high', 'std'
    """
    base_sims = compute_layer_cosine_similarity(a, b)
    n_layers = len(base_sims)

    bootstrap_means = []
    for _ in range(n_bootstrap):
        indices = np.random.choice(n_layers, size=n_layers, replace=True)
        sample_sims = base_sims[indices]
        bootstrap_means.append(np.mean(sample_sims))

    bootstrap_means = np.array(bootstrap_means)
    alpha = (1 - ci) / 2

    return {
        "mean": np.mean(base_sims),
        "ci_low": np.percentile(bootstrap_means, alpha * 100),
        "ci_high": np.percentile(bootstrap_means, (1 - alpha) * 100),
        "std": np.std(bootstrap_means),
    }


def permutation_baseline(a, b, n_permutations=500):
    """
    Compute expected similarity under random routing permutation.

    Shuffles expert assignments within each layer and computes similarity.
    This gives a baseline for "what similarity would we expect by chance?"

    Returns:
        dict with 'mean', 'std', 'p_value'
    """
    a_norm = a / (a.sum(axis=1, keepdims=True) + 1e-9)
    b_norm = b / (b.sum(axis=1, keepdims=True) + 1e-9)

    observed_sim = np.mean(compute_layer_cosine_similarity(a, b))

    permuted_sims = []
    for _ in range(n_permutations):
        perm_sims = []
        for li in range(a.shape[0]):
            a_shuffled = np.random.permutation(a_norm[li])
            sim = np.dot(a_shuffled, b_norm[li]) / (
                np.linalg.norm(a_shuffled) * np.linalg.norm(b_norm[li]) + 1e-9
            )
            perm_sims.append(sim)
        permuted_sims.append(np.mean(perm_sims))

    permuted_sims = np.array(permuted_sims)
    p_value = np.mean(permuted_sims >= observed_sim)

    return {
        "mean": np.mean(permuted_sims),
        "std": np.std(permuted_sims),
        "p_value": p_value,
        "observed": observed_sim,
    }


def load_balancing_baseline(
    num_layers, num_experts, num_tokens_a, num_tokens_b, top_k=8, n_simulations=200
):
    """
    Simulate expected similarity under load-balanced random routing.

    This models: "What similarity would we expect if routing was random
    but each expert was equally likely to be chosen (load-balanced)?"

    Returns:
        dict with 'mean', 'std', 'ci_low', 'ci_high'
    """
    routing_events_a = num_tokens_a * top_k
    routing_events_b = num_tokens_b * top_k

    expected_per_layer_a = routing_events_a / num_layers
    expected_per_layer_b = routing_events_b / num_layers

    simulated_sims = []
    for _ in range(n_simulations):
        counts_a = np.zeros((num_layers, num_experts))
        counts_b = np.zeros((num_layers, num_experts))

        for li in range(num_layers):
            for _ in range(int(expected_per_layer_a)):
                experts = np.random.choice(num_experts, size=top_k, replace=False)
                counts_a[li, experts] += 1
            for _ in range(int(expected_per_layer_b)):
                experts = np.random.choice(num_experts, size=top_k, replace=False)
                counts_b[li, experts] += 1

        sims = compute_layer_cosine_similarity(counts_a, counts_b)
        simulated_sims.append(np.mean(sims))

    simulated_sims = np.array(simulated_sims)

    return {
        "mean": np.mean(simulated_sims),
        "std": np.std(simulated_sims),
        "ci_low": np.percentile(simulated_sims, 2.5),
        "ci_high": np.percentile(simulated_sims, 97.5),
    }


def compute_length_normalized_signature(counts):
    """
    Compute length-normalized signature (entropy-normalized).

    Returns signature normalized to have equal entropy contribution per layer.
    """
    normalized = np.zeros_like(counts, dtype=float)
    for li in range(counts.shape[0]):
        total = counts[li].sum()
        if total > 0:
            p = counts[li] / total
            entropy = -np.sum(p[p > 0] * np.log2(p[p > 0] + 1e-9))
            max_entropy = np.log2(counts.shape[1])
            if entropy > 0:
                normalized[li] = p * (entropy / max_entropy)
            else:
                normalized[li] = p
    return normalized


def main():
    st.set_page_config(
        page_title="MoE-Xray Compare",
        page_icon="⚖️",
        layout="wide",
    )

    st.title("⚖️ MoE-Xray: Trace Comparison")

    trace_a_path = os.environ.get("MOEXRAY_TRACE_A", "trace_a.jsonl")
    trace_b_path = os.environ.get("MOEXRAY_TRACE_B", "trace_b.jsonl")

    col1, col2 = st.columns(2)
    with col1:
        trace_a_path = st.text_input(
            "Trace A (reference)",
            value=trace_a_path,
            help="Path to first trace file",
        )
    with col2:
        trace_b_path = st.text_input(
            "Trace B (comparison)",
            value=trace_b_path,
            help="Path to second trace file",
        )

    if not Path(trace_a_path).exists():
        st.error(f"Trace A not found: {trace_a_path}")
        return
    if not Path(trace_b_path).exists():
        st.error(f"Trace B not found: {trace_b_path}")
        return

    meta_a, steps_a = load_trace(Path(trace_a_path))
    meta_b, steps_b = load_trace(Path(trace_b_path))

    num_layers_a = meta_a.get("num_layers", 16)
    num_experts_a = meta_a.get("num_experts", 64)
    num_layers_b = meta_b.get("num_layers", 16)
    num_experts_b = meta_b.get("num_experts", 64)

    if num_layers_a != num_layers_b or num_experts_a != num_experts_b:
        st.warning(
            f"Different architectures: A={num_layers_a}L/{num_experts_a}E, "
            f"B={num_layers_b}L/{num_experts_b}E"
        )

    num_layers = min(num_layers_a, num_layers_b)
    num_experts = min(num_experts_a, num_experts_b)

    counts_a = compute_expert_counts(steps_a, num_layers_a, num_experts_a)[
        :num_layers, :num_experts
    ]
    counts_b = compute_expert_counts(steps_b, num_layers_b, num_experts_b)[
        :num_layers, :num_experts
    ]

    len_a = len(steps_a)
    len_b = len(steps_b)
    len_ratio = max(len_a, len_b) / min(len_a, len_b)

    with st.sidebar:
        st.header("Trace A Info")
        st.text(f"Model: {meta_a['model_id'].split('/')[-1]}")
        st.text(f"Prompt: {meta_a['prompt'][:50]}...")
        st.text(f"Tokens: {len_a}")

        st.header("Trace B Info")
        st.text(f"Model: {meta_b['model_id'].split('/')[-1]}")
        st.text(f"Prompt: {meta_b['prompt'][:50]}...")
        st.text(f"Tokens: {len_b}")

        if len_ratio > 1.5:
            st.warning(
                f"⚠️ **Length mismatch**: {len_ratio:.1f}x difference. "
                "Cosine similarity may be inflated. See 'Statistical Rigor' tab."
            )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "🔥 Side-by-Side Heatmaps",
            "📊 Layer Similarity",
            "🎯 Expert Diff",
            "📈 Stats Comparison",
            "🔬 Statistical Rigor",
            "📖 How to Interpret",
        ]
    )

    with tab1:
        st.subheader("Expert Usage Heatmaps")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"**Trace A:** `{Path(trace_a_path).name}`")
            st.caption(f"Prompt: {meta_a['prompt'][:80]}...")

            fig_a = px.imshow(
                counts_a,
                labels=dict(x="Expert ID", y="Layer", color="Count"),
                x=list(range(num_experts)),
                y=list(range(num_layers)),
                color_continuous_scale="Viridis",
                aspect="auto",
            )
            fig_a.update_layout(
                height=500,
                xaxis=dict(tickmode="linear", dtick=4),
                yaxis=dict(tickmode="linear", dtick=1),
            )
            st.plotly_chart(fig_a, use_container_width=True)

        with col2:
            st.markdown(f"**Trace B:** `{Path(trace_b_path).name}`")
            st.caption(f"Prompt: {meta_b['prompt'][:80]}...")

            fig_b = px.imshow(
                counts_b,
                labels=dict(x="Expert ID", y="Layer", color="Count"),
                x=list(range(num_experts)),
                y=list(range(num_layers)),
                color_continuous_scale="Viridis",
                aspect="auto",
            )
            fig_b.update_layout(
                height=500,
                xaxis=dict(tickmode="linear", dtick=4),
                yaxis=dict(tickmode="linear", dtick=1),
            )
            st.plotly_chart(fig_b, use_container_width=True)

        st.markdown("""
        **Quick Comparison:**
        - Look for **brighter columns** = more used experts
        - **Dark columns** = potentially dead experts
        - **Different patterns** = different routing behavior
        """)

    with tab2:
        st.subheader("Layer-wise Cosine Similarity")

        sims = compute_layer_cosine_similarity(counts_a, counts_b)
        mean_sim = np.mean(sims)
        jaccard = compute_jaccard_overlap(counts_a, counts_b)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Mean Cosine Similarity", f"{mean_sim:.4f}")
        with col2:
            st.metric("Min Similarity", f"{np.min(sims):.4f}", f"Layer {np.argmin(sims)}")
        with col3:
            st.metric("Jaccard Overlap", f"{jaccard:.4f}")

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=list(range(num_layers)),
                y=sims,
                mode="lines+markers",
                name="Cosine Similarity",
                line=dict(width=3, color="#636EFA"),
                marker=dict(size=10),
            )
        )
        fig.add_hline(
            y=mean_sim,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {mean_sim:.3f}",
        )
        fig.update_layout(
            xaxis_title="Layer",
            yaxis_title="Cosine Similarity",
            height=500,
            yaxis=dict(range=[0, 1.05]),
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        **Interpretation:**
        - **Similarity = 1.0**: Identical routing patterns
        - **Similarity > 0.8**: Very similar routing (likely same task type)
        - **Similarity 0.5-0.8**: Moderate difference (different but related tasks)
        - **Similarity < 0.5**: Very different routing (completely different tasks)
        
        **Layer patterns:**
        - Early layers (0-4) often show lower similarity (task-specific syntax)
        - Middle layers (5-10) may converge
        - Late layers (11-15) can diverge for semantic differences
        """)

    with tab3:
        st.subheader("Expert Usage Difference")

        a_norm = counts_a / (counts_a.sum(axis=1, keepdims=True) + 1e-9)
        b_norm = counts_b / (counts_b.sum(axis=1, keepdims=True) + 1e-9)
        diff = a_norm - b_norm

        fig_diff = px.imshow(
            diff,
            labels=dict(x="Expert ID", y="Layer", color="A - B"),
            x=list(range(num_experts)),
            y=list(range(num_layers)),
            color_continuous_scale="RdBu_r",
            aspect="auto",
            zmin=-0.1,
            zmax=0.1,
        )
        fig_diff.update_layout(
            height=600,
            xaxis=dict(tickmode="linear", dtick=4),
            yaxis=dict(tickmode="linear", dtick=1),
        )
        st.plotly_chart(fig_diff, use_container_width=True)

        st.markdown("""
        **Color Interpretation:**
        - 🔴 **Red (positive)**: Expert more used in Trace A
        - 🔵 **Blue (negative)**: Expert more used in Trace B
        - ⚪ **White**: Equal usage
        
        **What to look for:**
        - Clusters of red/blue = systematic differences
        - Speckled pattern = random variation
        - Entire layers colored = task-specific specialization
        """)

        top_diffs = []
        for li in range(num_layers):
            for ei in range(num_experts):
                if abs(diff[li, ei]) > 0.02:
                    top_diffs.append(
                        {
                            "layer": li,
                            "expert": ei,
                            "diff": diff[li, ei],
                            "a_pct": a_norm[li, ei] * 100,
                            "b_pct": b_norm[li, ei] * 100,
                        }
                    )

        if top_diffs:
            top_diffs.sort(key=lambda x: abs(x["diff"]), reverse=True)
            st.subheader("Top Differences (>2%)")

            import pandas as pd

            df = pd.DataFrame(top_diffs[:20])
            df["diff"] = df["diff"].apply(lambda x: f"{x:+.1%}")
            df["a_pct"] = df["a_pct"].apply(lambda x: f"{x:.1f}%")
            df["b_pct"] = df["b_pct"].apply(lambda x: f"{x:.1f}%")
            df.columns = ["Layer", "Expert", "A vs B", "A %", "B %"]
            st.dataframe(df, use_container_width=True)

    with tab4:
        st.subheader("Statistics Comparison")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Trace A Statistics")
            expert_totals_a = counts_a.sum(axis=0)
            st.metric("Total routing events", f"{int(counts_a.sum()):,}")
            st.metric("Most used expert", f"Expert {np.argmax(expert_totals_a)}")
            st.metric("Dead experts", f"{int((expert_totals_a == 0).sum())}")
            st.metric("Usage std (layer)", f"{np.std(counts_a.sum(axis=1)):.1f}")

            per_layer_entropy_a = []
            for li in range(num_layers):
                p = counts_a[li] / (counts_a[li].sum() + 1e-9)
                p = p[p > 0]
                entropy = -np.sum(p * np.log2(p + 1e-9))
                per_layer_entropy_a.append(entropy)
            st.metric("Mean entropy", f"{np.mean(per_layer_entropy_a):.2f} bits")

        with col2:
            st.markdown("### Trace B Statistics")
            expert_totals_b = counts_b.sum(axis=0)
            st.metric("Total routing events", f"{int(counts_b.sum()):,}")
            st.metric("Most used expert", f"Expert {np.argmax(expert_totals_b)}")
            st.metric("Dead experts", f"{int((expert_totals_b == 0).sum())}")
            st.metric("Usage std (layer)", f"{np.std(counts_b.sum(axis=1)):.1f}")

            per_layer_entropy_b = []
            for li in range(num_layers):
                p = counts_b[li] / (counts_b[li].sum() + 1e-9)
                p = p[p > 0]
                entropy = -np.sum(p * np.log2(p + 1e-9))
                per_layer_entropy_b.append(entropy)
            st.metric("Mean entropy", f"{np.mean(per_layer_entropy_b):.2f} bits")

        st.markdown("---")
        st.subheader("Entropy per Layer")

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=list(range(num_layers)),
                y=per_layer_entropy_a,
                mode="lines+markers",
                name="Trace A",
                line=dict(width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(range(num_layers)),
                y=per_layer_entropy_b,
                mode="lines+markers",
                name="Trace B",
                line=dict(width=2),
            )
        )
        max_entropy = np.log2(num_experts)
        fig.add_hline(
            y=max_entropy,
            line_dash="dash",
            line_color="gray",
            annotation_text=f"Max: {max_entropy:.1f}",
        )
        fig.update_layout(
            xaxis_title="Layer",
            yaxis_title="Entropy (bits)",
            height=400,
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab5:
        st.subheader("🔬 Statistical Rigor")
        st.markdown("""
        This tab provides principled baselines and confidence intervals for interpreting similarity scores.
        """)

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📊 Bootstrapped Confidence Interval")
            st.caption("Resamples layers with replacement to estimate uncertainty")

            with st.spinner("Computing bootstrap CI..."):
                bootstrap_result = bootstrap_cosine_similarity(counts_a, counts_b, n_bootstrap=1000)

            st.metric(
                "Mean Similarity",
                f"{bootstrap_result['mean']:.4f}",
                f"95% CI: [{bootstrap_result['ci_low']:.4f}, {bootstrap_result['ci_high']:.4f}]",
            )

            st.markdown(f"""
            **Interpretation:**
            - If asked "is 0.75 significantly different from 0.80?", check if 0.80 falls within the CI
            - Narrow CI = stable estimate across layers
            - Wide CI = high layer-to-layer variability
            """)

        with col2:
            st.markdown("### 🎲 Permutation Baseline")
            st.caption("Shuffles expert assignments to compute chance-level similarity")

            with st.spinner("Running permutations..."):
                perm_result = permutation_baseline(counts_a, counts_b, n_permutations=500)

            st.metric(
                "Observed vs Random",
                f"{perm_result['observed']:.4f}",
                f"Random baseline: {perm_result['mean']:.4f} ± {perm_result['std']:.4f}",
            )

            p_val = perm_result["p_value"]
            if p_val < 0.001:
                sig_text = "p < 0.001 (highly significant)"
            elif p_val < 0.01:
                sig_text = f"p = {p_val:.3f} (significant)"
            elif p_val < 0.05:
                sig_text = f"p = {p_val:.3f} (marginally significant)"
            else:
                sig_text = f"p = {p_val:.3f} (not significant)"

            st.metric("Statistical Significance", sig_text)

            st.markdown(f"""
            **Interpretation:**
            - If p < 0.05: similarity is higher than expected by chance
            - If p > 0.05: observed similarity could occur randomly
            - Random baseline ≈ 1/num_experts for uniform routing
            """)

        st.markdown("---")

        st.markdown("### ⚖️ Load-Balancing Baseline")
        st.caption("""
        Simulates expected similarity if routing was random but load-balanced 
        (each expert equally likely). This is the "null hypothesis" for non-collapsed routing.
        """)

        with st.spinner("Simulating load-balanced routing..."):
            lb_result = load_balancing_baseline(
                num_layers,
                num_experts,
                len_a,
                len_b,
                top_k=meta_a.get("top_k", 8),
                n_simulations=200,
            )

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                "Load-Balanced Expected",
                f"{lb_result['mean']:.4f}",
                f"95% CI: [{lb_result['ci_low']:.4f}, {lb_result['ci_high']:.4f}]",
            )
        with col2:
            observed = bootstrap_result["mean"]
            lb_z = (observed - lb_result["mean"]) / (lb_result["std"] + 1e-9)
            st.metric("Z-score vs Baseline", f"{lb_z:.2f}σ")
        with col3:
            if observed > lb_result["ci_high"]:
                st.metric("Conclusion", "Above baseline", "Similar routing patterns")
            elif observed < lb_result["ci_low"]:
                st.metric("Conclusion", "Below baseline", "Task-differentiated routing")
            else:
                st.metric("Conclusion", "Within baseline", "Random-like routing")

        st.markdown(f"""
        **Interpretation:**
        - **Above baseline**: Routing is MORE similar than random → same task type OR possible collapse
        - **Within baseline**: Routing looks random → no strong task conditioning
        - **Below baseline**: Routing is MORE different than random → task-differentiated (expected for different tasks)
        """)

        st.markdown("---")

        st.markdown("### ⚠️ Normalization Warnings")

        if len_ratio > 1.5:
            st.warning(f"""
            **Length mismatch detected**: Trace A has {len_a} tokens, Trace B has {len_b} tokens ({len_ratio:.1f}x difference).
            
            **Impact on Cosine Similarity:**
            - Longer traces have more routing events → potentially sparser vectors
            - Sparse vectors can inflate similarity when both have zeros
            - Consider using entropy-normalized signatures for fair comparison
            """)

            if st.button("Compute Entropy-Normalized Similarity"):
                sig_a = compute_length_normalized_signature(counts_a)
                sig_b = compute_length_normalized_signature(counts_b)
                norm_sims = compute_layer_cosine_similarity(sig_a, sig_b)

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Original Similarity", f"{np.mean(sims):.4f}")
                with col2:
                    st.metric("Entropy-Normalized", f"{np.mean(norm_sims):.4f}")

                diff_pct = (np.mean(norm_sims) - np.mean(sims)) / np.mean(sims) * 100
                if abs(diff_pct) > 5:
                    st.info(f"Normalization changed similarity by {diff_pct:+.1f}%")
        else:
            st.success(
                f"Trace lengths are similar ({len_a} vs {len_b} tokens). No normalization needed."
            )

        sparsity_a = (counts_a == 0).sum() / counts_a.size
        sparsity_b = (counts_b == 0).sum() / counts_b.size

        if sparsity_a > 0.5 or sparsity_b > 0.5:
            st.warning(f"""
            **High sparsity detected**: 
            - Trace A: {sparsity_a:.1%} zeros
            - Trace B: {sparsity_b:.1%} zeros
            
            High sparsity can inflate cosine similarity. Consider:
            1. Using Jaccard overlap as a complementary metric
            2. Aggregating across layers to reduce dimensionality
            3. Using entropy-normalized signatures
            """)

    with tab6:
        st.subheader("How to Interpret Trace Comparisons")

        st.markdown("""
        ## Understanding Routing Differences
        
        When comparing two traces, you're asking: **"Did the model use the same experts for these two prompts?"**
        
        ### What High Similarity Means (>0.8)
        - The prompts likely belong to the **same task category**
        - The model uses similar "reasoning patterns"
        - Example: Two coding prompts
        
        ### What Low Similarity Means (<0.5)
        - The prompts are **fundamentally different**
        - Different expert specialization activated
        - Example: A math prompt vs a creative story
        
        ### Layer-wise Patterns
        
        | Layer Range | What It Controls | Typical Behavior |
        |-------------|------------------|------------------|
        | 0-4 | Syntax, tokens | High task-specificity |
        | 5-10 | Semantics, structure | Moderate convergence |
        | 11-15 | High-level reasoning | Task-dependent divergence |
        
        ### Common Patterns
        
        1. **Same category, different prompts**: High similarity (>0.8)
        2. **Different categories**: Low similarity (<0.6)
        3. **Code vs natural language**: Large early-layer differences
        4. **Math vs story**: Large late-layer differences
        
        ### Using This for Debugging
        
        - **Unexpected low similarity** for similar tasks → Check for routing issues
        - **High similarity** across all layers → Possible expert collapse
        - **Specific layer divergence** → Investigate that layer's specialization
        
        ## Statistical Rigor
        
        The "Statistical Rigor" tab provides three baselines:
        
        1. **Bootstrapped CI**: Quantifies uncertainty in similarity estimate
        2. **Permutation baseline**: What similarity would we expect by chance?
        3. **Load-balancing baseline**: What if routing was random but balanced?
        
        **Key question**: Is the observed similarity meaningfully different from baseline?
        
        If yes → The routing is task-conditioned (good sign)
        If no → Routing is random-like (might indicate issues)
        """)


if __name__ == "__main__":
    main()
