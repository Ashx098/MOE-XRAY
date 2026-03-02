# MoE-Xray: Interpretation Guide

## Table of Contents
1. [Understanding MoE Architecture](#understanding-moe-architecture)
2. [Token Journey (Educational Tab)](#token-journey-educational-tab)
3. [Expert Usage Heatmap](#expert-usage-heatmap)
4. [Token Routing Map](#token-routing-map)
5. [Entropy Analysis](#entropy-analysis)
6. [Key Metrics](#key-metrics)
7. [Diagnosing Issues](#diagnosing-issues)
8. [Research Applications](#research-applications)
9. [Model Specifications](#model-specifications)
10. [Dashboard Features Guide](#dashboard-features-guide)
11. [Key Research Findings](#key-research-findings)

---

## Key Research Findings

After extensive experimentation (80 traces, 4 categories), we demonstrated:

### Task-Conditioned Routing

| Metric | Value |
|--------|-------|
| Within-category similarity | **0.844 ± 0.088** |
| Across-category similarity | **0.623 ± 0.169** |
| Cohen's d | **1.44** (LARGE effect) |

### Baseline Validation

| Comparison | Value | Interpretation |
|------------|-------|----------------|
| Within-category | 0.844 | Above LB baseline |
| Load-balancing baseline | 0.767 | Expected under uniform routing |
| Across-category | 0.623 | Below LB baseline |
| **Clean separation** | ✓ | Within > LB > Across |

### Linear Separability

| Metric | Value |
|--------|-------|
| Cross-validated accuracy | **92.5% ± 6.1%** |
| Macro F1 | **0.93** |
| Random baseline | 25% |
| Label-shuffle accuracy | 21% (signal destroyed) |

**Key claim:** "Routing signatures contain linearly separable task information."

### Confusion Pattern

| True\Pred | Code | Factual | Math | Story |
|-----------|------|---------|------|-------|
| Code | 18 | 1 | 1 | 0 |
| Factual | 1 | 19 | 0 | 0 |
| Math | 1 | 1 | 17 | 1 |
| Story | 0 | 0 | 0 | 20 |

- **Story**: Perfectly separable — creative narrative has distinct routing
- **Math ↔ Code**: Partial overlap — both involve structured reasoning
- **Factual**: Near-perfect separation

---

## Model Specifications

### OLMoE-1B-7B-0125-Instruct Architecture

**VERIFIED SPECIFICATIONS** (triple-checked):

| Parameter | Value | Verification |
|-----------|-------|--------------|
| **Total Experts** | **64** | ✅ Model config.json |
| **Active Experts** | **8 per token** | ✅ top_k=8 in config |
| **Total Layers** | **16** | ✅ Model config.json |
| **Expert Size** | ~100M parameters each | Calculated from total |
| **Active Parameters** | ~1B (8 × 100M) | Per token |
| **Total Parameters** | ~7B (64 × 100M) | All experts |
| **Quantization** | 4-bit (bnb4-nf4) | Used in traces |
| **Router Output** | 64-way softmax | Probability distribution |
| **Trace Format** | v1.1 | Current version |

**Common Confusion Clarified:**
- ❌ "~50 experts" - INCORRECT
- ✅ "64 experts total, 8 active per token" - CORRECT

When you see expert IDs like 40, 50, 60 in visualizations, these are **individual expert identifiers**, not counts. Expert IDs range from 0 to 63 (64 total).

**Data Flow:**
```
Input Token
    ↓
Router computes 64 scores
    ↓
Softmax → 64 probabilities
    ↓
Select Top-8 (highest prob)
    ↓
8 Experts process in parallel
    ↓
Weighted combination (by prob)
    ↓
Output to next layer
```

---

## Token Journey (Educational Tab)

### Purpose

The **Token Journey** tab is designed for **learning and education**. It allows you to follow a single token through all 16 layers, seeing exactly how the MoE mechanism processes it step-by-step.

### Interface Components

#### 1. Educational Overview
**"What is MoE?" Expandable Section**
- Dense vs MoE architecture comparison
- Visual diagrams showing the difference
- Key concepts explained:
  - **64 Experts**: Available networks (only 8 active)
  - **Router**: Decision-making component
  - **Sparse Activation**: Compute savings
  - **16 Layers**: Processing pipeline

#### 2. Token Selector
**Choose any token from the sequence:**
- Dropdown shows: `"Position X: 'token_text'"`
- Displays token type: "Prompt" or "Generated"
- Total tokens: 16 prompt + 32 generated = 48 in default trace

#### 3. Layer Navigation
**Interactive layer traversal:**
- **Slider**: Drag to move through layers 0-15
- **Previous/Next Buttons**: Step one layer at a time
- **Current Layer Highlight**: Shows where you are

#### 4. Router Decision Visualization
**Bar Chart (Left Panel):**
- Shows top-8 expert probabilities for current layer
- Sorted by probability (highest first)
- Color coding:
  - 🔴 Red: Top-1 expert (highest probability)
  - 🟢 Teal: Other 7 experts
- Exact probability values displayed on bars

**Top-1 Summary:**
- Expert ID and probability prominently shown
- Green checkmark indicates selection

#### 5. Active Experts Display
**Expert Cards (Right Panel):**
- 8 cards showing active experts
- Each card displays:
  - Expert ID (e.g., "Expert 47")
  - Selection probability (e.g., "p=0.182")
  - Rank indicator (e.g., "⭐ TOP-1" or "#3")
- Visual styling:
  - Red border for top-1 expert
  - Teal border for others
  - Bold text for top-1

**Processing Explanation:**
```
1. Token enters layer
2. Router computes scores for all 64 experts
3. Softmax converts to probabilities
4. Top-8 experts selected
5. Each expert processes token independently
6. Results weighted by probability
7. Combined output goes to next layer
```

#### 6. Journey Summary Timeline
**Visual timeline showing all 16 layers:**
- 16 boxes in a row (one per layer)
- Each box shows:
  - Layer number (L0-L15)
  - Top-1 expert ID
  - Probability (small text)
- **Red highlight**: Current layer you're viewing
- **Pattern recognition**:
  - Notice how different layers pick different experts
  - Early layers (0-4) vs late layers (12-15) patterns
  - Which layers are most consistent

### What You Learn

**From Following One Token:**

1. **Routing Dynamics**
   - See probabilities change layer by layer
   - Understand why we track 8 experts, not 1
   - Observe how confident the router is

2. **Layer Specialization**
   - Notice early layers often pick similar experts
   - Late layers show more variation
   - Different tokens trigger different patterns

3. **Top-8 vs Top-1**
   - Even "lower-ranked" experts contribute meaningfully
   - Probabilities often close (e.g., 0.15 vs 0.12)
   - Ensemble effect: multiple perspectives combined

**Example Walkthrough:**

```
Token: "routing" (Position 5)

Layer 0: Expert 24 (p=0.168) - General processing
Layer 1: Expert 18 (p=0.167) - Feature detection
Layer 2: Expert 30 (p=0.357) - High activation!
Layer 3: Expert 39 (p=0.271) - Semantic processing
...
Layer 14: Expert 29 (p=0.158) - Late-layer synthesis

Key Observation: Layer 2 uses Expert 30 with p=0.357 
(very high), suggesting this expert handles technical 
vocabulary or specific linguistic patterns.
```

### Tips for Effective Learning

1. **Compare Different Tokens:**
   - Select "MoE" (technical term) vs "the" (common word)
   - Notice routing differences
   - Technical terms often have distinctive patterns

2. **Focus on One Layer Across Tokens:**
   - Keep slider on Layer 8
   - Change token selector
   - See how layer 8 treats different inputs

3. **Look for Anomalies:**
   - Very high probability (>0.3): Strong specialization
   - Very low probability (<0.1): Uncertain routing
   - Same expert across all layers: Generalist pattern

4. **Understand the Math:**
   - Output = Σ(probability_i × expert_i_output)
   - Weighted average of 8 expert perspectives
   - Higher weight = more influence on final result

### Common Questions Answered

**Q: Why not just use the top-1 expert?**
A: Top-8 provides:
- Ensemble effect (multiple "opinions")
- Better gradients during training
- Load balancing (uses more experts)
- Robustness (not over-reliant on single expert)

**Q: Why 64 experts? Why not 32 or 128?**
A: Trade-offs:
- **64**: Good diversity without routing randomness
- **32**: May not have enough specialization
- **128**: Harder to train, more prone to dead experts

**Q: Can I see all 64 experts?**
A: The trace only stores top-8 for efficiency. Full 64-way distribution would make traces 8x larger.

---

## Dashboard Features Guide

Traditional dense models process every token through every parameter. MoE models are different:

- **64 Expert Networks**: Each expert is a smaller neural network (~100M parameters)
- **16 Layers**: Like standard transformers, but each layer contains a MoE block
- **Top-8 Routing**: For each token, a router selects the 8 most relevant experts
- **Sparse Activation**: Only 1B parameters active per token (out of 7B total)

### Why Track Routing?

Understanding routing reveals:
- Which experts specialize in what (syntax vs semantics, English vs code)
- Whether training caused "expert collapse" (only using 2-3 experts)
- Layer specialization patterns (early vs late layers)
- Dead experts (wasted capacity that can be pruned)

---

## Expert Usage Heatmap

### What You See

**Axes:**
- **X-axis**: Expert ID (0-63) - each of the 64 available experts
- **Y-axis**: Layer (0-15) - each of the 16 transformer layers
- **Color**: Frequency count - how often expert appears in top-8

**Views:**

1. **Raw Count Heatmap (Viridis)**
   - Bright yellow = heavily used expert (30+ times)
   - Dark purple = rarely used (0-5 times)
   - Shows absolute popularity

2. **Normalized View (%) (RdYlBu_r)**
   - Red = high percentage of layer's routing budget
   - Blue = low percentage
   - Shows relative importance within each layer

3. **Bar Chart View**
   - Easier to identify "spikes" (hot experts)
   - Each color = different layer
   - Compare across experts side-by-side

### How to Interpret

**Healthy Patterns:**
- Most experts show some usage (no large dark patches)
- Different layers favor different experts (specialization)
- No single expert dominates everything

**Warning Signs:**
- **Vertical stripes**: One expert used everywhere (over-reliance)
- **Horizontal bands**: Layer uses only 2-3 experts (collapse)
- **Large dark regions**: Dead experts (unused capacity)

**Layer Specialization Insights:**
- **Early layers (0-4)**: Often handle token-level patterns, punctuation, syntax
- **Middle layers (5-10)**: Build phrase and clause representations
- **Late layers (11-15)**: Semantic meaning, task completion, high-level concepts

### Example Analysis

> "Expert 6 appears in layers 0, 2, 8, 14"
> - This suggests Expert 6 is a "generalist" handling multiple abstraction levels
>
> "Layer 12 only uses experts 40-50"
> - High specialization! Layer 12 may handle a specific linguistic feature
>
> "Experts 30-40 never appear"
> - Dead experts - candidates for pruning or need investigation

---

## Token Routing Map

### What You See

**Axes:**
- **X-axis**: Token position in sequence (0 to prompt_length + generated_length)
- **Y-axis**: Layer (0-15) - routing decision at each layer
- **Color**: Top-1 expert ID (the #1 choice among top-8)

**Token Sequence Display:**
- Shows actual text below the heatmap
- Prompt tokens labeled with position numbers

### How to Interpret

**Reading the Map:**
- Each column = one token's 16-layer journey
- Each row = one layer's choices across all tokens
- Color continuity = routing consistency

**Patterns to Identify:**

1. **Vertical Stripes (Token-Level)**
   - Multiple layers choose same expert for one token
   - Suggests strong feature detection (e.g., all layers agree "function" is code-related)

2. **Horizontal Bands (Layer-Level)**
   - A layer consistently picks certain experts
   - Shows layer specialization

3. **Color Clustering**
   - Similar colors = similar routing decisions
   - Dissimilar tokens should have different patterns

4. **Prompt vs Generation Boundary**
   - Usually visible as a pattern shift
   - Input processing vs output generation may use different strategies

**Healthy vs Unhealthy:**
- **Healthy**: Looks like "colorful static" - varied routing
- **Unhealthy**: Large uniform color blocks - collapse or over-specialization

### Research Questions This Answers

- "Does the word 'Paris' route similarly to 'London'?" (geographic similarity)
- "Do code tokens use different experts than English?" (domain specialization)
- "Does the model reuse experts for repeated phrases?" (pattern matching)

---

## Entropy Analysis

### What is Routing Entropy?

Entropy measures the "uncertainty" or "spread" of the router's decision:

**Formula:** H = -Σ pᵢ × log₂(pᵢ)

Where pᵢ are the softmax probabilities over the 8 selected experts.

**Scale:**
- **0 bits**: Router is 100% certain (one expert has p=1.0)
- **3 bits**: Maximum uncertainty (all 8 experts equally likely, p=0.125 each)

### The Plot

**Elements:**
- **X-axis**: Layer number (0-15)
- **Y-axis**: Entropy in bits
- **White line**: Mean entropy across all tokens
- **Red shaded area**: ±1 standard deviation
- **Red dashed line**: Theoretical maximum (3.0 bits for top-8)

**Statistics Table:**
- **Mean**: Average entropy for the layer
- **Std**: Variation across tokens
- **Min/Max**: Range observed

### How to Interpret

**High Entropy (>2.9 bits):**
- Router spreads load across many experts
- Healthy, balanced routing
- Model utilizing capacity well

**Medium Entropy (2.0-2.9 bits):**
- Some preference for certain experts
- May indicate emerging specialization
- Monitor for collapse

**Low Entropy (<1.5 bits):**
- Router heavily favors 1-2 experts
- **Warning sign**: Potential collapse
- Check if this is intentional (e.g., task-specific fine-tuning)

**Zero Entropy (0 bits):**
- Router always picks same expert
- **Critical issue**: Complete collapse
- Model degraded to dense equivalent

**Layer Patterns:**
- **Decreasing entropy** (high→low layers): Model becomes more confident/compressed
- **Increasing entropy** (low→high layers): Model considers more options for complex decisions
- **Uniform entropy**: All layers equally uncertain/confident

### Example Analysis

> "Layer 0 entropy: 2.998 ± 0.001"
> - Nearly uniform routing at input layer
> - Model keeping options open for initial processing
>
> "Layer 15 entropy: 2.5 ± 0.5"
> - More selective in final layers
> - Higher variance suggests context-dependent routing
>
> "All layers at 3.0 bits"
> - Suspiciously uniform - verify router isn't outputting uniform logits

---

## Key Metrics

### Total Routing Events
**What it is:** Sum of all expert selections across all tokens and layers
**Healthy range:** Scales with (tokens × layers × top_k)
**Anomalies:** Sudden drops indicate generation stopped early

### Most Used Expert
**What it is:** Expert appearing most frequently in top-8
**Interpretation:**
- Moderate dominance (10-20% of events): Generalist expert
- High dominance (>30%): Possible over-reliance
- Check if this expert handles "default" or "common" patterns

### Dead Experts (Unused)
**What it is:** Count of experts with zero appearances
**Healthy:** 0-5 dead experts acceptable
**Warning:** 10+ dead experts suggests:
- Training instability
- Insufficient data diversity
- Pruning opportunity (or debugging needed)

### Average Layer Imbalance (σ)
**What it is:** Standard deviation of expert usage counts per layer
**Interpretation:**
- **Low σ (<5)**: Balanced usage
- **Medium σ (5-15)**: Some specialization
- **High σ (>20)**: Heavy imbalance, potential issues

**Formula:** For each layer, calculate std(counts[expert_0], counts[expert_1], ..., counts[expert_63])

---

## Diagnosing Issues

### Issue: Expert Collapse

**Symptoms:**
- Entropy < 1.0 bits
- 90% of routing goes to 2-3 experts
- Dead experts count > 30

**Possible Causes:**
1. Fine-tuning on narrow domain
2. Learning rate too high
3. Router initialization problems
4. Dataset bias

**Verification:**
- Compare with base model trace
- Check if collapse happened during training

### Issue: Dead Experts

**Symptoms:**
- Dark vertical stripes in heatmap
- Experts with 0 usage

**Possible Causes:**
1. Never initialized properly
2. Outcompeted by other experts
3. Gradient starvation

**Actions:**
- If base model has dead experts: Architecture issue
- If only fine-tuned model: Training data too narrow

### Issue: Uniform Routing (Too Random)

**Symptoms:**
- All entropy exactly 3.0 bits
- No visible patterns in token map
- All experts used equally

**Possible Causes:**
1. Router not learning (frozen or broken)
2. Temperature too high in sampling
3. Load balancing loss overwhelming

**Verification:**
- Check router gradient flow
- Verify loss components

### Issue: Layer-Wise Anomalies

**Symptoms:**
- Single layer with very different patterns
- Entropy spike/drop in one layer

**Possible Causes:**
1. Gradient vanishing/exploding at that depth
2. Bug in layer implementation
3. Natural specialization (may be OK)

---

## Research Applications

### 1. Comparing Prompts
**Question:** "Does 'Explain quantum physics' use different experts than 'Write Python code'?"
**Method:** Trace both, compare heatmaps and entropy
**Insight:** Domain specialization patterns

### 2. Checkpoint Analysis
**Question:** "Did my fine-tuning break anything?"
**Method:** Compare base vs fine-tuned traces
**Metrics:** Cosine similarity, Jaccard overlap, dead expert count

### 3. Quantization Effects
**Question:** "Does 4-bit quantization change routing?"
**Method:** Trace FP16 vs INT4 models
**Expected:** Routing should be similar (cosine sim > 0.9)

### 4. Layer Pruning
**Question:** "Can I remove layers 8-10?"
**Method:** Check if their routing patterns are redundant
**Evidence:** High correlation with adjacent layers

### 5. Expert Merging
**Question:** "Which experts are similar?"
**Method:** Cluster experts by their token/position preferences
**Implementation:** Use routing patterns as feature vectors

### 6. Routing Stability
**Question:** "Is routing deterministic for similar inputs?"
**Method:** Trace same prompt multiple times with temperature=0
**Expected:** Identical routing (greedy decoding)

---

## Dashboard Features Guide

### Tab 1: 📊 Expert Usage

**Purpose:** Understand which experts are used and how layers specialize

**Features:**
1. **Raw Count Heatmap**
   - 64 experts × 16 layers matrix
   - Viridis color scale
   - Identifies hot/cold experts

2. **Normalized View (%)**
   - Shows relative usage per layer
   - RdYlBu_r color scale (red = high %)
   - Highlights layer specialization

3. **Layer Statistics**
   - Total routing events counter
   - Most used expert identification
   - Dead expert counter
   - Imbalance measurement (σ)

4. **Expert Usage Distribution (Bar Chart)**
   - Side-by-side comparison
   - Each layer different color
   - Easier pattern spotting than heatmap

**When to use:** Initial analysis, identifying specialization, finding dead experts

---

### Tab 2: 🗺️ Token Routing Map

**Purpose:** See routing decisions for all tokens across all layers

**Features:**
1. **Token × Layer Heatmap**
   - X-axis: All tokens in sequence
   - Y-axis: 16 layers
   - Color: Top-1 expert ID
   - Plasma color scale

2. **Token Sequence Display**
   - Full text shown below heatmap
   - Position labels for reference
   - Distinguishes prompt vs generation

**When to use:** Comparing tokens, finding patterns, debugging specific positions

---

### Tab 3: 📈 Entropy Analysis

**Purpose:** Assess routing health and uncertainty

**Features:**
1. **Entropy Curve Plot**
   - Mean entropy per layer
   - ±1 standard deviation band
   - Max entropy reference line
   - Interactive hover

2. **Statistics Table**
   - Mean, std, min, max per layer
   - Sortable data
   - Exportable

**When to use:** Health checks, collapse detection, layer behavior analysis

---

### Tab 4: 🎓 Token Journey (Educational)

**Purpose:** Learn MoE mechanics by following individual tokens

**Features:**
1. **Architecture Explanation**
   - Expandable educational content
   - Diagrams and concepts
   - Dense vs MoE comparison

2. **Token Selector**
   - Dropdown of all tokens
   - Type indicator (prompt/generated)
   - Position display

3. **Layer Navigation**
   - Slider (0-15)
   - Previous/Next buttons
   - Visual progress indicator

4. **Router Decision Visualization**
   - Bar chart of top-8 probs
   - Color-coded (red = top-1)
   - Exact values shown

5. **Active Experts Display**
   - 8 expert cards
   - Border colors indicate rank
   - Processing explanation text

6. **Journey Summary Timeline**
   - All 16 layers at once
   - Top-1 expert per layer
   - Red highlight for current layer

**When to use:** Learning MoE, understanding mechanics, teaching others

---

## Navigation Tips

**For Quick Health Check:**
1. Open Tab 3 (Entropy) - verify >2.5 bits
2. Open Tab 1 (Expert Usage) - check dead expert count
3. Review statistics cards

**For Deep Analysis:**
1. Tab 1: Identify hot experts and layer patterns
2. Tab 2: Find interesting tokens with unusual routing
3. Tab 4: Follow those tokens step-by-step
4. Compare multiple traces: `moexray compare-view trace1.jsonl trace2.jsonl`

**For Learning:**
1. Start with Tab 4 explanation section
2. Pick a common word ("the") and follow it
3. Pick a technical word ("routing") and compare
4. Read about entropy in Tab 3

---

## Glossary

- **Expert**: One of 64 sub-networks specialized for specific patterns
- **Router**: Gating network that selects which experts process each token
- **Top-k**: Number of experts selected per token (8 for OLMoE)
- **Entropy**: Measure of routing uncertainty (0=certain, 3=uniform)
- **Dead Expert**: Expert never selected in a trace
- **Expert Collapse**: Model only uses small subset of experts
- **Load Balancing**: Keeping expert usage roughly equal
- **Token Position**: Index in sequence (0 = first token)
- **Layer**: One of 16 transformer blocks
- **Prompt**: Input text provided to model
- **Generation**: Text produced by model

---

## Quick Reference Card

| Metric | Good | Bad | Action |
|--------|------|-----|--------|
| Entropy | >2.5 bits | <1.5 bits | Check for collapse |
| Dead Experts | 0-5 | >20 | Investigate training |
| Most Used % | <25% | >50% | Check over-reliance |
| Imbalance σ | <10 | >25 | Review load balancing |
| Cosine Sim (compare) | >0.9 | <0.7 | Significant drift |
| Jaccard Overlap | >0.8 | <0.5 | Different routing strategies |

---

## Support

For issues or questions:
1. Check trace.jsonl format matches expected schema
2. Verify model generates text correctly
3. Compare with baseline traces
4. Review this guide for interpretation patterns
