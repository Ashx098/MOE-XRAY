"""Streamlit app for visualizing MoE routing traces."""

import json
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


def compute_top1_expert_map(steps, num_layers):
    """Extract top-1 expert for each token per layer."""
    records = []
    for step in steps:
        top1_per_layer = []
        for layer_idx, (experts, probs) in enumerate(zip(step["topk_experts"], step["topk_probs"])):
            # Choose top-1 as argmax of probs
            top1_idx = int(np.argmax(probs))
            top1_expert = experts[top1_idx]
            top1_per_layer.append(top1_expert)

        records.append(
            {
                "token_position": step["token_position"],
                "token_str": step["token_str"],
                "top1_per_layer": top1_per_layer,
            }
        )
    return records


def compute_entropy_per_layer(steps):
    """Compute entropy stats per layer."""
    layer_probs = {}
    for step in steps:
        for layer_idx, probs in enumerate(step["topk_probs"]):
            if layer_idx not in layer_probs:
                layer_probs[layer_idx] = []
            p = np.array(probs)
            p = p / p.sum()
            entropy = -np.sum(p * np.log2(p + 1e-9))
            layer_probs[layer_idx].append(entropy)

    stats = []
    for layer_idx in sorted(layer_probs.keys()):
        entropies = layer_probs[layer_idx]
        stats.append(
            {
                "layer": layer_idx,
                "mean": np.mean(entropies),
                "std": np.std(entropies),
                "min": np.min(entropies),
                "max": np.max(entropies),
            }
        )
    return stats


def main():
    import os

    st.set_page_config(
        page_title="MoE-Xray",
        page_icon="🔬",
        layout="wide",
    )

    st.title("🔬 MoE-Xray: Routing Visualizer")

    default_path = os.environ.get("MOEXRAY_TRACE_FILE", "trace.jsonl")
    trace_path = st.sidebar.text_input(
        "Trace file path",
        value=default_path,
        help="Path to trace.jsonl file",
    )

    if not Path(trace_path).exists():
        st.error(f"Trace file not found: {trace_path}")
        st.info("Run: `moexray trace --prompt 'Hello' --out trace.jsonl` to generate a trace")
        return

    meta, steps = load_trace(Path(trace_path))

    num_layers = meta.get("num_layers", 16)
    num_experts = meta.get("num_experts", 64)

    # Sidebar info
    st.sidebar.header("Trace Info")
    st.sidebar.text(f"Model: {meta['model_id'].split('/')[-1]}")
    st.sidebar.text(f"Quant: {meta['quant']}")
    st.sidebar.text(f"Layers: {num_layers}")
    st.sidebar.text(f"Experts: {num_experts}")
    st.sidebar.text(f"Top-k: {meta['top_k_experts']}")
    st.sidebar.text(f"Prompt tokens: {meta.get('prompt_tokens', 'N/A')}")
    st.sidebar.text(f"Generated: {sum(1 for s in steps if s['step_type'] == 'gen')}")

    st.sidebar.markdown("---")
    st.sidebar.header("Prompt")
    st.sidebar.text(meta["prompt"][:200])

    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Expert Usage",
            "🗺️ Token Routing Map",
            "📈 Entropy Analysis",
            "🎓 Token Journey (Learn MoE)",
        ]
    )

    counts = compute_expert_counts(steps, num_layers, num_experts)

    with tab1:
        st.subheader("Expert Usage Heatmap")
        st.caption("X-axis: Expert ID | Y-axis: Layer | Color: Count of appearances in top-k")

        with st.expander("📖 How to interpret this heatmap", expanded=False):
            st.markdown("""
            **What you're looking at:**
            - **X-axis (0-63)**: Each of the 64 expert networks in the model
            - **Y-axis (0-15)**: Each of the 16 transformer layers
            - **Color**: How many times that expert was selected (brighter = more used)
            
            **Key patterns to identify:**
            - 🟡 **Yellow spots**: Popular experts used frequently
            - 🟣 **Purple spots**: Rarely used experts (potentially "dead")
            - **Vertical stripes**: One expert used across many layers (generalist)
            - **Horizontal bands**: Layer specializing in specific experts
            
            **What this tells you:**
            - Which experts are "hot" (carrying the load)
            - Layer specialization (early vs late layers favor different experts)
            - Potential dead experts (dark columns = wasted capacity)
            
            **Healthy vs Unhealthy:**
            - ✅ **Good**: Varied colors, no single expert dominates, different layers look different
            - ⚠️ **Warning**: Large dark patches (unused experts), one expert is bright everywhere
            """)

        fig = px.imshow(
            counts,
            labels=dict(x="Expert ID", y="Layer", color="Count"),
            x=list(range(num_experts)),
            y=list(range(num_layers)),
            color_continuous_scale="Viridis",
            aspect="auto",
        )
        fig.update_layout(
            height=600,
            xaxis=dict(tickmode="linear", dtick=4),
            yaxis=dict(tickmode="linear", dtick=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Normalized view
        st.subheader("Normalized View (%)")
        st.caption("Expert usage as percentage of layer's total routing decisions")

        normalized = counts / (counts.sum(axis=1, keepdims=True) + 1e-9) * 100

        fig2 = px.imshow(
            normalized,
            labels=dict(x="Expert ID", y="Layer", color="Percentage (%)"),
            x=list(range(num_experts)),
            y=list(range(num_layers)),
            color_continuous_scale="RdYlBu_r",
            aspect="auto",
            zmin=0,
            zmax=min(np.percentile(normalized[normalized > 0], 95), 20),
        )
        fig2.update_layout(
            height=600,
            xaxis=dict(tickmode="linear", dtick=4),
            yaxis=dict(tickmode="linear", dtick=1),
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Stats
        st.subheader("Layer Statistics")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            total_events = int(counts.sum())
            st.metric("Total routing events", f"{total_events:,}")
        with col2:
            expert_totals = counts.sum(axis=0)
            most_used = int(np.argmax(expert_totals))
            st.metric(
                "Most used expert", f"Expert {most_used}", f"{int(expert_totals[most_used])} times"
            )
        with col3:
            dead_count = int((counts.sum(axis=0) == 0).sum())
            st.metric("Dead experts (unused)", dead_count)
        with col4:
            usage_std = float(np.std(counts.sum(axis=1)))
            st.metric("Avg layer imbalance (σ)", f"{usage_std:.1f}")

        # Bar chart
        st.subheader("Expert Usage Distribution")
        fig3 = go.Figure()
        for layer_idx in range(num_layers):
            fig3.add_trace(
                go.Bar(
                    name=f"Layer {layer_idx}",
                    x=list(range(num_experts)),
                    y=counts[layer_idx].tolist(),
                    opacity=0.7,
                )
            )
        fig3.update_layout(
            barmode="group",
            xaxis_title="Expert ID",
            yaxis_title="Count",
            height=500,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with tab2:
        st.subheader("Token × Layer Routing Map")
        st.caption("X-axis: Token position | Y-axis: Layer | Color: Top-1 expert ID")

        records = compute_top1_expert_map(steps, num_layers)

        token_positions = [r["token_position"] for r in records]
        layer_indices = list(range(num_layers))

        top1_matrix = np.zeros((num_layers, len(records)), dtype=int)
        for ti, rec in enumerate(records):
            for li, exp in enumerate(rec["top1_per_layer"]):
                top1_matrix[li, ti] = exp

        # Use discrete colors for expert IDs
        fig = px.imshow(
            top1_matrix,
            labels=dict(x="Token Position", y="Layer", color="Top-1 Expert"),
            x=[r["token_str"][:10] for r in records],
            y=layer_indices,
            color_continuous_scale="plasma",
            aspect="auto",
        )
        fig.update_layout(height=600, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

        # Show token text below
        st.subheader("Token Sequence")
        token_text = " ".join([r["token_str"] for r in records])
        st.code(token_text, language=None)

        st.caption("Hover to see token strings. Color = expert ID selected at that layer.")

    with tab3:
        st.subheader("Routing Entropy per Layer")
        st.caption(
            f"Max entropy for k={meta['top_k_experts']}: {np.log2(meta['top_k_experts']):.2f} bits"
        )

        stats = compute_entropy_per_layer(steps)
        layers = [s["layer"] for s in stats]
        means = [s["mean"] for s in stats]
        stds = [s["std"] for s in stats]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=layers,
                y=means,
                mode="lines+markers",
                name="Mean Entropy",
                line=dict(width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=layers,
                y=[m + s for m, s in zip(means, stds)],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=layers,
                y=[m - s for m, s in zip(means, stds)],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                name="±1 std",
            )
        )
        fig.add_hline(
            y=np.log2(meta["top_k_experts"]),
            line_dash="dash",
            line_color="red",
            annotation_text="Max (uniform)",
        )
        fig.update_layout(
            xaxis_title="Layer",
            yaxis_title="Entropy (bits)",
            height=500,
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Entropy stats table
        st.subheader("Entropy Statistics by Layer")
        import pandas as pd

        df = pd.DataFrame(stats)
        df = df.round(3)
        st.dataframe(df, use_container_width=True)

    with tab4:
        st.subheader("🎓 Token Journey: How MoE Works")
        st.caption("Follow a single token through all 16 layers to understand the MoE mechanism")

        with st.expander("📚 What is MoE? Click to learn", expanded=True):
            st.markdown("""
            ## Mixture of Experts (MoE) Architecture
            
            ### Traditional Dense Model
            ```
            Input Token → [All Parameters] → Output
            (7B parameters active)
            ```
            
            ### MoE Model
            ```
            Input Token → Router → Select Top-8 Experts → Combine → Output
                              ↓
                        64 Experts Available
                        (only 8 active = ~1B params)
            ```
            
            **Key Concepts:**
            
            1. **Experts (64 total)**: Smaller neural networks (~100M params each)
               - Each expert specializes in different patterns
               - Some handle syntax, others semantics, code, math, etc.
            
            2. **Router**: Decides which experts to use for each token
               - Outputs probability distribution over 64 experts
               - Selects top-8 with highest probabilities
               - These 8 process the token in parallel
            
            3. **Sparse Activation**: Only 1B active of 7B total parameters
               - Massive compute savings
               - Enables larger models that fit in same GPU memory
            
            4. **16 Layers**: Like standard transformers
               - Each layer has its own router
               - Different layers specialize (early = syntax, late = semantics)
            """)

        # Select token
        st.markdown("---")
        st.subheader("Select a Token to Trace")

        token_options = [
            (i, f"Position {s['token_position']}: '{s['token_str']}'") for i, s in enumerate(steps)
        ]

        col1, col2 = st.columns([2, 1])
        with col1:
            selected_idx = st.selectbox(
                "Choose token:",
                range(len(token_options)),
                format_func=lambda i: token_options[i][1],
                help="Select any token from the sequence to see its routing journey",
            )
        with col2:
            token_type = steps[selected_idx]["step_type"]
            st.metric("Token Type", "Prompt" if token_type == "prompt" else "Generated")

        selected_step = steps[selected_idx]
        token_str = selected_step["token_str"]
        token_pos = selected_step["token_position"]
        topk_experts = selected_step["topk_experts"]
        topk_probs = selected_step["topk_probs"]

        st.markdown(f"### Following: **'{token_str}'** (Position {token_pos})")

        # Layer selector
        st.markdown("---")
        st.subheader("Step Through Layers")
        st.info(
            "👆 Use the slider or buttons below to see how this token is processed layer by layer"
        )

        col1, col2, col3 = st.columns([1, 3, 1])

        with col2:
            current_layer = st.slider(
                "Layer", 0, num_layers - 1, 0, help="Move through the 16 layers"
            )

        with col1:
            if st.button("⏮️ Previous", disabled=(current_layer == 0)):
                st.session_state.layer = current_layer - 1
        with col3:
            if st.button("Next ⏭️", disabled=(current_layer == num_layers - 1)):
                st.session_state.layer = current_layer + 1

        # Display current layer info
        st.markdown(f"## Layer {current_layer}")

        # Get data for current layer
        experts_current = topk_experts[current_layer]
        probs_current = topk_probs[current_layer]

        # Create visualization
        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("### 🎯 Router Decision")
            st.markdown("The router assigned these probabilities:")

            # Bar chart of probabilities
            fig_router = go.Figure()
            sorted_idx = np.argsort(probs_current)[::-1]

            fig_router.add_trace(
                go.Bar(
                    x=[f"E{experts_current[i]}" for i in sorted_idx],
                    y=[probs_current[i] for i in sorted_idx],
                    marker_color=[
                        "#ff6b6b" if i == 0 else "#4ecdc4" for i in range(len(sorted_idx))
                    ],
                    text=[f"{probs_current[i]:.3f}" for i in sorted_idx],
                    textposition="auto",
                )
            )
            fig_router.update_layout(
                title="Top-8 Expert Probabilities",
                xaxis_title="Expert ID",
                yaxis_title="Probability",
                height=400,
                showlegend=False,
            )
            st.plotly_chart(fig_router, use_container_width=True)

            # Top-1 highlight
            top1_expert = experts_current[np.argmax(probs_current)]
            top1_prob = max(probs_current)
            st.success(f"**Top-1 Choice:** Expert {top1_expert} (p={top1_prob:.3f})")

        with col2:
            st.markdown("### 🏭 Active Experts")
            st.markdown(f"Token '{token_str}' is processed by **8 experts** in parallel:")

            # Create expert cards
            expert_cols = st.columns(4)
            for i, (exp_id, prob) in enumerate(zip(experts_current, probs_current)):
                with expert_cols[i % 4]:
                    is_top1 = i == np.argmax(probs_current)
                    border_color = "#ff6b6b" if is_top1 else "#4ecdc4"
                    weight = "bold" if is_top1 else "normal"

                    st.markdown(
                        f"""
                    <div style="border: 2px solid {border_color}; border-radius: 10px; padding: 10px; margin: 5px;">
                        <p style="margin: 0; font-weight: {weight};">Expert {exp_id}</p>
                        <p style="margin: 0; font-size: 0.8em;">p={prob:.3f}</p>
                        <p style="margin: 0; font-size: 0.7em; color: {"#ff6b6b" if is_top1 else "#666"};">
                            {"⭐ TOP-1" if is_top1 else f"#{i + 1}"}
                        </p>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )

            st.markdown("""
            **What happens:**
            1. Token embedding enters layer
            2. Router computes 64 scores (one per expert)
            3. Softmax → probabilities
            4. Top-8 selected (shown above)
            5. Each expert processes token independently
            6. Results weighted by probabilities and summed
            7. Output goes to next layer
            """)

        # Navigation summary
        st.markdown("---")
        st.subheader("Journey Summary")

        # Show all layers' top-1 choices
        journey_cols = st.columns(min(16, num_layers))
        for layer_idx in range(min(16, num_layers)):
            with journey_cols[layer_idx]:
                experts_layer = topk_experts[layer_idx]
                probs_layer = topk_probs[layer_idx]
                top1_exp = experts_layer[np.argmax(probs_layer)]
                top1_prob = max(probs_layer)

                is_current = layer_idx == current_layer
                bg_color = "#ff6b6b" if is_current else "#f0f0f0"
                text_color = "white" if is_current else "black"

                st.markdown(
                    f"""
                <div style="background-color: {bg_color}; color: {text_color}; padding: 8px; 
                            border-radius: 5px; text-align: center; font-size: 0.8em;">
                    <strong>L{layer_idx}</strong><br>
                    E{top1_exp}<br>
                    <small>{top1_prob:.2f}</small>
                </div>
                """,
                    unsafe_allow_html=True,
                )

        st.markdown("""
        **Understanding the Journey:**
        - Each box shows the **top-1 expert** chosen at that layer
        - Red box = current layer you're viewing
        - Notice how different layers pick different experts!
        - Early layers (0-4) often handle basic patterns
        - Late layers (12-15) handle complex semantics
        """)

        st.markdown("---")
        with st.expander("🔍 Deep Dive: Why Top-8? Why Not Top-1?"):
            st.markdown("""
            **Why select 8 experts instead of just 1?**
            
            1. **Ensemble Effect**: Multiple experts contribute different "perspectives"
            2. **Smooth Gradients**: Backpropagation works better with weighted combination
            3. **Load Balancing**: Forces model to use more experts (prevents collapse)
            4. **Capacity**: 8 × 100M = 800M active params, enough for complex patterns
            
            **Why 64 experts total?**
            - Enough diversity to specialize (syntax, semantics, code, math, etc.)
            - Not so many that routing becomes random
            - Fits efficiently in GPU memory with 4-bit quantization
            
            **The Math:**
            ```
            output = Σᵢ₌₁⁸ (probᵢ × expertᵢ(token))
            ```
            Weighted average of 8 expert outputs based on router probabilities.
            """)


if __name__ == "__main__":
    main()
