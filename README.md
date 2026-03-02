# MoE-XRay

**Mixture-of-Experts Routing Analysis Toolkit**

A comprehensive toolkit for tracing, analyzing, and monitoring routing behavior in MoE language models. This project provides research-grade tools for understanding expert activation patterns and production-ready health monitoring capabilities.

---

## Table of Contents

- [Overview](#overview)
- [Key Findings](#key-findings)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [CLI Reference](#cli-reference)
- [Core Metrics](#core-metrics)
- [Production Health Monitoring](#production-health-monitoring)
- [Research Experiments](#research-experiments)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [Documentation](#documentation)

---

## Overview

MoE-XRay enables three primary use cases:

### 1. Research
- Trace expert activation patterns during inference
- Analyze routing signatures across tasks and categories
- Measure expert specialization and task-conditioned routing
- Run controlled experiments with sanity checks

### 2. Production Monitoring
- Detect routing collapse (few experts handling most tokens)
- Monitor load balance and expert utilization
- Track entropy anomalies across layers
- Export metrics to Prometheus/Grafana

### 3. Visualization
- Interactive Streamlit dashboard
- Similarity heatmaps and clustering visualizations
- Token-level routing maps
- Layer-wise entropy analysis

### Supported Models

| Model | Layers | Experts | Top-K | Status |
|-------|--------|---------|-------|--------|
| OLMoE-1B-7B-0125-Instruct | 16 | 64 | 8 | ✅ Full support |
| Mixtral-8x7B | 32 | 8 | 2 | 🔶 Planned |
| Qwen1.5-MoE | 32 | 60 | 4 | 🔶 Planned |

---

## Key Findings

After extensive experimentation with 80 traces across 4 semantic categories:

### Main Result: Task-Conditioned Routing

| Metric | Value |
|--------|-------|
| Within-category similarity | **0.844 ± 0.088** |
| Across-category similarity | **0.623 ± 0.169** |
| Difference | **0.221** |
| Cohen's d | **1.44** (LARGE effect) |
| p-value | **< 1e-6** |

### Baseline Validation (Critical Sanity Check)

| Comparison | Value | Interpretation |
|------------|-------|----------------|
| Within-category | 0.844 | Above LB baseline |
| Load-balancing baseline | 0.767 | Expected under uniform routing |
| Across-category | 0.623 | Below LB baseline |
| **Clean separation** | ✓ | Within > LB > Across |

### Linear Separability (Classifier Results)

| Metric | Value |
|--------|-------|
| Cross-validated accuracy | **92.5% ± 6.1%** |
| Macro F1 | **0.93** |
| Random baseline | 25% |
| Label-shuffle accuracy | 21% (signal destroyed) |
| Seed variation | 93% ± 1.3% (stable) |

**Per-category F1:** Code 0.90, Factual 0.93, Math 0.89, Story 0.98

**Key claim:** "Routing signatures contain linearly separable task information."

### Validated Controls

| Control | Result | Status |
|---------|--------|--------|
| Label shuffle baseline | 21% (signal destroyed) | ✓ Passed |
| Equal-length control | d: 1.43 (unchanged) | ✓ Passed |
| Token-type stratification | All types d > 0.7 | ✓ Robust |
| Prompt vs generation | Both d > 1.4 | ✓ Robust |
| Mixed-style prompts | Follow task intent | ✓ Semantic |
| Layer-wise analysis | Peak d=1.73 at layer 13 | ✓ Structure |

### Conclusion

**Routing signatures in OLMoE differ systematically across prompt categories.** MoE routing is task-conditioned and measurable—not random or purely load-balanced. A simple linear classifier achieves 92.5% accuracy on task prediction from routing patterns alone.

---

## Installation

```bash
# Clone repository
git clone <repo-url>
cd moe-xray

# Install in development mode
pip install -e .

# Verify installation
python -m moexray.cli --help
```

### Requirements

```
torch>=2.0
transformers>=4.36
bitsandbytes>=0.41
accelerate>=0.25
click>=8.0
numpy>=1.24
scipy>=1.10
plotly>=5.18
streamlit>=1.29
pandas>=2.0
```

### Model Setup

Download OLMoE model (required for trace generation):

```bash
# Model will be auto-downloaded on first use, or specify path:
python -m moexray.cli trace --model models/OLMoE-1B-7B-0125-Instruct ...
```

---

## Quick Start

### Generate a Single Trace

```bash
python -m moexray.cli trace \
    --model models/OLMoE-1B-7B-0125-Instruct \
    --prompt "Write a Python function to reverse a string" \
    --out trace.jsonl \
    --max-new 64
```

### Batch Processing

```bash
# Generate traces for all prompts in a directory
python -m moexray.cli suite prompts/ \
    --model models/OLMoE-1B-7B-0125-Instruct \
    --out traces/ \
    --max-new 64 \
    --temperature 0.0

# Run full analysis
python -m moexray.cli analyze traces/ --out reports/
```

### Health Monitoring

```bash
# Single trace health report
python -m moexray.cli health trace.jsonl

# Batch health summary
python -m moexray.cli batch-health traces/ --output health_summary.json

# Prometheus export
python -m moexray.cli health trace.jsonl --format prometheus
```

### Interactive Visualization

```bash
# Single trace viewer
python -m moexray.cli view trace.jsonl --port 8501

# Compare two traces
python -m moexray.cli compare-view trace1.jsonl trace2.jsonl --port 8501
```

### Statistical Analysis

```bash
# Prove linear separability
python -m moexray.cli classify traces/ --cv-folds 5

# Validate baseline separation
python -m moexray.cli validate-baselines traces/ --output validation.json

# Compare with statistical rigor
python -m moexray.cli compare trace1.jsonl trace2.jsonl --stats
```

---

## Architecture

```
moe-xray/
├── src/moexray/
│   ├── cli.py                      # Command-line interface (16 commands)
│   │
│   ├── core/
│   │   ├── types.py                # Data structures (RoutingEvent, TraceMeta)
│   │   ├── io.py                   # Trace reading/writing (JSONL format)
│   │   ├── tracer.py               # Trace writer abstraction
│   │   ├── metrics.py              # Core metrics (entropy, gini, dead experts)
│   │   └── routing_metrics.py      # RoutingSignature, Stability, Specialization
│   │
│   ├── adapters/
│   │   ├── base.py                 # MoEAdapter abstract base class
│   │   └── olmoe.py                # OLMoE implementation
│   │
│   ├── analysis/
│   │   ├── suite_analysis.py       # Similarity matrix, hypothesis testing
│   │   └── sanity_checks.py        # Layer-wise, token-type, mixed-style analysis
│   │
│   ├── production/
│   │   ├── __init__.py             # Module exports
│   │   ├── health_monitor.py       # HealthReport, collapse detection
│   │   ├── batch_monitor.py        # Batch health summaries
│   │   └── export.py               # Prometheus/JSON export
│   │
│   ├── runners/
│   │   └── suite.py                # Batch trace generation runner
│   │
│   └── viz/
│       ├── streamlit_app.py        # Interactive dashboard
│       └── compare_app.py          # Trace comparison dashboard
│
├── scripts/
│   └── summarize.py                # Quick trace summary utility
│
├── prompts/                        # Input prompts (80 total)
│   ├── code/                       # 20 programming prompts
│   ├── math/                       # 20 math problems
│   ├── story/                      # 20 creative writing prompts
│   └── factual/                    # 20 factual Q&A prompts
│
├── traces_80/                      # Generated traces (80 files, ~22MB)
├── traces_mixed/                   # Mixed-style test traces (20 files)
├── reports_80/                     # Analysis outputs
│   ├── report.html                 # Full HTML report
│   ├── similarity_heatmap.html     # Interactive 80×80 heatmap
│   ├── stats.json                  # Statistical results
│   ├── sanity_checks.json          # All sanity check results
│   ├── label_shuffle_baseline.json
│   ├── equal_length_control.json
│   ├── mixed_style_analysis.json
│   └── batch_health_summary.json
│
├── docs/
│   ├── FULL_DOCUMENTATION.md       # Complete documentation
│   └── INTERPRETATION_GUIDE.md     # Metrics interpretation guide
│
├── PLAN.md                         # Strategic roadmap
└── README.md                       # This file
```

---

## CLI Reference

### `trace` — Generate Single Trace

```bash
python -m moexray.cli trace --model <path> --prompt <text> [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--model` | Required | Path to model weights |
| `--prompt` | Required | Input prompt text |
| `--out` | `trace.jsonl` | Output file path |
| `--max-new` | 64 | Max new tokens to generate |
| `--temperature` | 0.0 | Sampling temperature |
| `--topk` | 8 | Top-k experts to track |

**Example:**
```bash
python -m moexray.cli trace \
    --model models/OLMoE-1B-7B-0125-Instruct \
    --prompt "Explain quantum entanglement" \
    --out quantum_trace.jsonl \
    --max-new 128 \
    --temperature 0.0
```

---

### `suite` — Batch Trace Generation

```bash
python -m moexray.cli suite <prompt_dir> [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--model` | Required | Path to model weights |
| `--out` | `traces` | Output directory |
| `--max-new` | 64 | Max new tokens |
| `--temperature` | 0.0 | Sampling temperature |
| `--seed` | 42 | Random seed |
| `--category` | auto | Category label (auto from directory) |

**Directory structure expected:**
```
prompts/
├── code/001.txt, 002.txt, ...
├── math/001.txt, 002.txt, ...
├── story/001.txt, 002.txt, ...
└── factual/001.txt, 002.txt, ...
```

**Output naming:** `{category}__{prompt_id}.jsonl`

---

### `analyze` — Full Analysis Suite

```bash
python -m moexray.cli analyze <traces_dir> --out <output_dir>
```

**Generates:**
- `report.html` — Interactive HTML report
- `similarity_heatmap.html` — N×N similarity matrix
- `stats.json` — Statistical results (within/across category stats)

---

### `health` — Single Trace Health Report

```bash
python -m moexray.cli health <trace.jsonl> [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--format` | text | Output format (text/json/prometheus) |
| `--output` | stdout | Output file path |
| `--collapse-k` | 8 | Top-k experts for collapse detection |
| `--collapse-warning` | 0.5 | Warning threshold (ratio) |
| `--collapse-critical` | 0.8 | Critical threshold (ratio) |

**Example output:**
```
Health Report: code__001
==================================================
Timestamp: 2026-03-02T12:34:56
Model: OLMoE-1B-7B-0125-Instruct

COLLAPSE DETECTION:
  Detected: False
  Severity: none
  Top-k ratio: 34.2%

LOAD BALANCE:
  Gini coefficient: 0.156
  Underutilized (<1%): 12 experts
  Overutilized (>10%): 0 experts
  Dead (0 count): 0 experts

ENTROPY:
  Mean: 5.246 / 6.000 bits
  Utilization: 87.4%
  Anomalous layers: 0

STABILITY:
  Mean hard: 0.020
  Mean soft: 0.052
  Low stability tokens: 0

ALERTS: 0
```

---

### `batch-health` — Batch Health Summary

```bash
python -m moexray.cli batch-health <traces_dir> --output <file.json>
```

**Output:**
```
Batch Health Summary
==================================================
Traces processed: 80
Traces with collapse: 0
Traces with dead experts: 0
Mean Gini coefficient: 0.156 ± 0.027
Mean entropy: 5.246 ± 0.210 bits
Mean stability: 0.020 ± 0.002
Total alerts: 122 (0 critical, 80 warning)
```

---

### `metrics` — Compute Routing Metrics

```bash
# Routing stability
python -m moexray.cli metrics <trace.jsonl> --stability

# Routing signature
python -m moexray.cli metrics <trace.jsonl> --signature

# By step type (prompt or gen)
python -m moexray.cli metrics <trace.jsonl> --stability --step-type prompt
```

---

### `compare` — Compare Two Traces (CLI)

```bash
python -m moexray.cli compare <trace1.jsonl> <trace2.jsonl>
python -m moexray.cli compare <trace1.jsonl> <trace2.jsonl> --stats
```

**Output:**
- Per-layer cosine similarity
- Jaccard overlap of expert usage
- Summary statistics

**With `--stats` flag:**
- 95% bootstrapped confidence interval
- Permutation baseline (random shuffle)
- Load-balancing baseline (expected under uniform routing)
- P-value and Z-score for significance testing
- Length mismatch warning when comparing traces of different sizes

**Example:**
```
Mean cosine similarity: 0.7460
95% CI: [0.7047, 0.7811]
Random baseline: 0.3863 ± 0.0205 (p < 0.001)
Load-balancing baseline: 0.8616 ± 0.0052 (Z = -22.16σ)
→ BELOW baseline: Task-differentiated routing
```

---

### `compare-view` — Interactive Trace Comparison

```bash
python -m moexray.cli compare-view <trace1.jsonl> <trace2.jsonl> --port 8501
```

Opens Streamlit comparison dashboard with 6 tabs:
1. **Side-by-Side Heatmaps** — Expert usage for both traces
2. **Layer Similarity** — Per-layer cosine similarity with CI
3. **Expert Diff** — Heatmap of usage differences (red = more in A, blue = more in B)
4. **Stats Comparison** — Side-by-side metrics (entropy, dead experts, etc.)
5. **Statistical Rigor** — Bootstrap CI, permutation test, load-balancing baseline
6. **How to Interpret** — Guide for understanding results

---

### `validate-baselines` — Critical Sanity Check

```bash
python -m moexray.cli validate-baselines <traces_dir> --output validation.json
```

**The Final Nail**: Validates that routing behavior is task-conditioned.

**What it checks:**
1. **Within-category similarity > LB baseline** — Same-task traces use similar experts
2. **Across-category similarity < LB baseline** — Different-task traces use different experts
3. **Clean separation** — Confirms task-conditioned routing

**Example output:**
```
Within-category similarity:  0.8435 ± 0.0879
Across-category similarity:  0.6225 ± 0.1687
Load-balancing baseline:     0.7665 ± 0.0112

1. Within-category > LB baseline? ✓ YES
2. Across-category < LB baseline? ✓ YES
3. Within vs Across separation: 0.2210 ✓ STRONG

✓ CLEAN SEPARATION ACHIEVED
```

**Interpretation:**
- **Clean separation**: Within > LB > Across → Task-conditioned routing confirmed
- **No separation**: LB model may not capture routing constraints fully

---

### `classify` — Prove Linear Separability

```bash
python -m moexray.cli classify <traces_dir> --cv-folds 5
```

**The critical test**: Can routing signatures predict task category?

A simple logistic regression on 1024-dimensional routing signatures (16 layers × 64 experts):

```
Cross-validated accuracy: 0.9250 ± 0.0612
Random baseline: 0.2500
Improvement: 270%

→ EXCELLENT: Routing signatures contain linearly separable task information
```

**Per-category performance:**
| Category | Precision | Recall | F1 |
|----------|-----------|--------|-----|
| Code | 0.90 | 0.90 | 0.90 |
| Factual | 0.90 | 0.95 | 0.93 |
| Math | 0.94 | 0.85 | 0.89 |
| Story | 0.95 | 1.00 | 0.98 |

**Key claim**: "Routing signatures contain linearly separable task information."

---

### `specialization` — Expert Specialization

```bash
python -m moexray.cli specialization <traces_dir> --threshold 1.5 --top 10
```

**Output:**
- Specialists per category
- Top specialized experts
- Category-expert affinity mapping

---

### `split-signatures` — Prompt vs Generation

```bash
python -m moexray.cli split-signatures <traces_dir>
```

Compares routing signatures from prompt tokens vs generated tokens.

---

### `token-types` — Token Type Stratification

```bash
python -m moexray.cli token-types <traces_dir>
```

Analyzes signatures by token type: alphabetic, numeric, punctuation, code symbols.

---

### `view` — Interactive Dashboard

```bash
python -m moexray.cli view <trace.jsonl> --port 8501
```

Opens Streamlit dashboard with 4 tabs:
1. **Expert Usage** — Heatmap of expert counts per layer
2. **Token Routing Map** — Top-1 expert per token×layer
3. **Entropy Analysis** — Per-layer entropy with std bands
4. **Token Journey** — Educational MoE explanation

---

### `summarize` — Quick Trace Summary

```bash
python -m moexray.cli summarize <trace.jsonl>
```

---

### `signatures` — Multi-Trace Comparison

```bash
python -m moexray.cli signatures <trace1.jsonl> <trace2.jsonl> --labels "code,math"
```

---

## Core Metrics

### Routing Signature Vector

A **1024-dimensional vector** representing expert activation patterns:

```
Signature = [layer_0_experts, layer_1_experts, ..., layer_15_experts]
          = [64 dims] × 16 layers = 1024 dims
```

**Computation:**
1. Count expert activations per layer across all tokens
2. Normalize by total activations
3. L2-normalize the final vector

**Usage:**
```python
from moexray.core.routing_metrics import compute_routing_signature

sig = compute_routing_signature("trace.jsonl")
similarity = sig.cosine_similarity(other_sig)
distance = sig.euclidean_distance(other_sig)
```

---

### Routing Stability Score

Measures routing consistency across layers for each token.

**Hard Stability:**
```
hard_stability = count(layer.top1 == mode(top1s)) / num_layers
```
Fraction of layers where the top-1 expert is the most common one.

**Soft Stability:**
```
soft_stability = 1 - mean(KL_divergence)
```
Based on KL divergence between routing distributions.

**Interpretation:**
- **Low stability (~0.02) is NORMAL** for MoE models
- Each layer has independent routing decisions
- High stability would indicate unusual routing behavior

---

### Expert Specialization Index

Measures category preference for each expert:

```
specialization_index = P(expert | category) / P(expert)
```

- **Index > 1**: Expert over-represented in category
- **Index < 1**: Expert under-represented in category
- **Index ≈ 1**: No category preference

---

### Load Balance Metrics

#### Gini Coefficient

```python
from moexray.core.metrics import load_balance_gini

gini = load_balance_gini(expert_counts)
# 0.0 = perfect balance (all experts equal)
# 1.0 = maximal imbalance (one expert does everything)
```

**OLMoE observed:** 0.156 ± 0.027 (good balance)

#### Routing Entropy

```python
from moexray.core.metrics import routing_entropy

entropy = routing_entropy(routing_probs)
# Max entropy for 64 experts = log2(64) = 6 bits
```

**OLMoE observed:** 5.25 ± 0.21 bits (87% of max)

#### Dead Experts

```python
from moexray.core.metrics import dead_experts

dead = dead_experts(expert_counts, threshold=0)
# Returns list of expert IDs with zero activations
```

**OLMoE observed:** 0 dead experts across 80 traces

---

## Production Health Monitoring

### HealthReport Structure

```python
@dataclass
class HealthReport:
    # Identification
    trace_id: str
    timestamp: str
    model_name: str
    
    # Collapse detection
    collapse_detected: bool
    collapse_severity: str      # "none", "warning", "critical"
    collapse_ratio: float       # % tokens by top-k experts
    
    # Load balance
    gini_coefficient: float
    expert_utilization: Dict[int, float]  # expert_id -> %
    underutilized_experts: List[int]       # < 1% of total
    overutilized_experts: List[int]        # > 10% of total
    dead_experts_list: List[int]           # 0 activations
    
    # Entropy
    mean_entropy: float
    max_entropy: float            # Theoretical max (log2(num_experts))
    entropy_per_layer: List[float]
    entropy_anomalies: List[Dict] # [{layer, entropy, z_score}]
    
    # Stability
    mean_hard_stability: float
    mean_soft_stability: float
    low_stability_tokens: List[Dict]
    
    # Token counts
    total_tokens: int
    prompt_tokens: int
    generation_tokens: int
    
    # Alerts
    alerts: List[Alert]
```

### Alert System

| Category | Level | Trigger |
|----------|-------|---------|
| `collapse` | **critical** | Top-8 experts handle > 80% of tokens |
| `collapse` | warning | Top-8 experts handle > 50% of tokens |
| `utilization` | warning | Any expert has zero activations |
| `utilization` | info | > 10% of experts underutilized |
| `entropy` | info | Layer entropy z-score > 2.0 |
| `stability` | warning | > 10% tokens with stability < 0.2 |

### Prometheus Export

```bash
python -m moexray.cli health trace.jsonl --format prometheus
```

**Sample output:**
```
# HELP moe_routing_collapse_detected Whether routing collapse is detected
# TYPE moe_routing_collapse_detected gauge
moe_routing_collapse_detected{trace_id="code__001",model="OLMoE-1B-7B"} 0

# HELP moe_routing_gini_coefficient Gini coefficient of expert load balance
# TYPE moe_routing_gini_coefficient gauge
moe_routing_gini_coefficient{trace_id="code__001",model="OLMoE-1B-7B"} 0.156000

# HELP moe_routing_entropy_mean Mean routing entropy across layers
# TYPE moe_routing_entropy_mean gauge
moe_routing_entropy_mean{trace_id="code__001",model="OLMoE-1B-7B"} 5.246000

# HELP moe_routing_entropy_per_layer Entropy per layer
# TYPE moe_routing_entropy_per_layer gauge
moe_routing_entropy_per_layer{trace_id="code__001",model="OLMoE-1B-7B",layer="0"} 5.123000
moe_routing_entropy_per_layer{trace_id="code__001",model="OLMoE-1B-7B",layer="1"} 5.287000
...
```

---

## Research Experiments

### Experiment Design

**Model:** OLMoE-1B-7B-0125-Instruct (4-bit quantization)

**Categories:** 4 semantic domains
- `code` — Programming tasks (functions, algorithms, debugging)
- `math` — Mathematical problems (arithmetic, algebra, word problems)
- `story` — Creative writing (narratives, dialogues, scenes)
- `factual` — Factual Q&A (science, history, geography)

**Prompts:** 20 per category (80 total)

**Generation settings:**
- `temperature = 0.0` (deterministic)
- `max_new_tokens = 64`
- `seed = 42`

### Main Results

| Metric | Value |
|--------|-------|
| Within-category pairs | 760 |
| Across-category pairs | 2400 |
| Within-category similarity | 0.842 ± 0.091 |
| Across-category similarity | 0.615 ± 0.173 |
| Difference | +0.228 |
| Cohen's d | **1.44** |
| t-statistic | 34.7 |
| p-value | 7.5e-224 |
| Permutation test p | 0.0 |

### Sanity Checks

#### 1. Label Shuffle Baseline

**Purpose:** Verify statistical validity

**Method:** Shuffle category labels 100 times, recompute Cohen's d

**Result:**
| Condition | Cohen's d |
|-----------|-----------|
| Original | 1.445 |
| Shuffled mean | -0.002 ± 0.031 |
| Shuffled range | [-0.046, 0.141] |

**Conclusion:** ✅ Effect collapses with shuffled labels

---

#### 2. Equal-Length Control

**Purpose:** Control for token length differences

**Method:** Truncate all traces to 73 tokens (minimum across categories)

**Result:**
| Condition | Cohen's d |
|-----------|-----------|
| Full traces | 1.445 |
| Truncated (73 tokens) | 1.430 |

**Conclusion:** ✅ Effect persists unchanged

---

#### 3. Token-Type Stratification

**Purpose:** Test if clustering is syntax-driven

**Method:** Compute signatures separately for each token type

**Result:**
| Token Type | Cohen's d | p-value |
|------------|-----------|---------|
| Alphabetic | 1.39 | 6.0e-209 |
| Punctuation | 1.51 | 1.3e-241 |
| Code symbols | 1.44 | 1.1e-222 |
| Numeric | 0.72 | 1.3e-18 |

**Conclusion:** ✅ All token types show clustering (not syntax-driven)

---

#### 4. Prompt vs Generation

**Purpose:** Determine which tokens drive clustering

**Method:** Compute signatures for prompt-only and generation-only tokens

**Result:**
| Token Source | Cohen's d | p-value |
|--------------|-----------|---------|
| Prompt-only | 1.61 | 4.0e-269 |
| Generation-only | 1.41 | 9.0e-214 |

**Conclusion:** ✅ Clustering in both; routing signal propagates

---

#### 5. Mixed-Style Prompts

**Purpose:** Test task intent vs surface style

**Method:** Create prompts with mismatched task/style:
- `math_story` — Math problems as narrative tales
- `code_narrative` — Code tasks as prose descriptions
- `factual_poetic` — Facts in poetic language
- `story_technical` — Stories in formal specification style

**Result:**
| Mixed Category | Task Advantage | Follows |
|----------------|----------------|---------|
| code_narrative | +0.04 | Task (code) |
| math_story | +0.05 | Task (math) |
| story_technical | +0.21 | Task (story) |
| factual_poetic | -0.17 | Style (story) |

**Summary:** 3/4 follow task intent

**Conclusion:** ✅ Routing follows task intent, not surface phrasing

---

#### 6. Layer-wise Separability

**Purpose:** Identify which layers show strongest clustering

**Method:** Compute Cohen's d for each layer's 64-dim signature

**Result:**
| Layer | Cohen's d | Separation |
|-------|-----------|------------|
| 13 | 1.73 | 0.322 |
| 1 | 1.52 | 0.171 |
| 0 | 1.47 | 0.107 |
| 12 | 1.39 | 0.159 |
| 11 | 1.21 | 0.123 |

**Conclusion:** ✅ Two-regime pattern — early surface detection + deep task processing

---

### Interpretation

**What we claim:**
- Routing signatures differ systematically across prompt categories
- Effect is large (d = 1.44) and statistically significant (p ≈ 0)
- Robust across all sanity checks

**What we do NOT claim:**
- Experts encode semantic meaning (correlation ≠ causation)
- Causal mechanism for routing behavior
- Findings generalize to all MoE models (tested only OLMoE)

---

## API Reference

### Core Module

```python
from moexray.core.routing_metrics import (
    # Classes
    RoutingSignature,          # 1024-dim routing vector
    RoutingStabilityResult,    # Per-token stability metrics
    ExpertSpecializationIndex, # Expert-category affinity
    
    # Functions
    compute_routing_signature,   # Get signature for a trace
    compute_routing_stability,   # Get per-token stability
    aggregate_stability_stats,   # Aggregate stability statistics
    compute_split_signatures,    # Prompt vs generation
    compute_token_type_signatures,  # By token type
    compute_expert_specialization_index,  # Expert specialization
    analyze_specialization,      # Full specialization analysis
)

from moexray.core.metrics import (
    routing_entropy,      # Shannon entropy of routing
    load_balance_gini,    # Gini coefficient
    dead_experts,         # Find unused experts
    expert_overlap_jaccard,  # Jaccard similarity
)

from moexray.core.io import (
    read_trace,   # Load trace from JSONL
    write_trace,  # Save trace to JSONL
    TraceMeta,    # Trace metadata
    RoutingStep,  # Single routing step
)

from moexray.core.types import (
    RoutingEvent,  # Raw routing event from hooks
    TraceMeta,     # Trace metadata
    SuiteManifest, # Batch suite manifest
)
```

### Analysis Module

```python
from moexray.analysis.suite_analysis import (
    load_signature,             # Load single signature
    compute_similarity_matrix,  # N×N cosine similarity
    compute_within_across_stats,  # Main statistics
    compute_layer_contributions,  # Per-layer analysis
    generate_heatmap,           # Interactive heatmap
    generate_html_report,       # Full HTML report
    analyze_traces,             # Main analysis pipeline
)

from moexray.analysis.sanity_checks import (
    analyze_token_length_balance,     # ANOVA on lengths
    analyze_token_type_stratification,  # By token type
    analyze_prompt_vs_generation,     # Prompt vs gen tokens
    analyze_layer_wise_separability,  # Per-layer d values
    run_all_sanity_checks,            # Run all checks
)
```

### Production Module

```python
from moexray.production import (
    # Classes
    HealthReport,   # Complete health report
    Alert,          # Single alert
    BatchSummary,   # Batch health summary
    
    # Functions
    generate_health_report,     # Generate single trace report
    batch_health_summary,        # Batch processing
    detect_collapse,             # Collapse detection
    compute_expert_utilization,  # Expert utilization %
    detect_entropy_anomalies,    # Find anomalous layers
    
    # Export
    export_prometheus_metrics,  # Prometheus format
    export_json_metrics,        # JSON format
    export_to_file,             # Write to file
)
```

### Adapters

```python
from moexray.adapters.base import MoEAdapter  # Abstract base
from moexray.adapters.olmoe import OLMoEAdapter  # OLMoE implementation

# Adapter interface
class MoEAdapter(ABC):
    @property
    @abstractmethod
    def num_layers(self) -> int: ...
    
    @property
    @abstractmethod
    def num_experts(self) -> int: ...
    
    @abstractmethod
    def load_model(self) -> None: ...
    
    @abstractmethod
    def install_hooks(self) -> None: ...
    
    @abstractmethod
    def remove_hooks(self) -> None: ...
    
    @abstractmethod
    def get_events(self) -> List[RoutingEvent]: ...
```

---

## Project Structure

### Source Files

| File | Lines | Purpose |
|------|-------|---------|
| `cli.py` | ~350 | 13 CLI commands |
| `core/routing_metrics.py` | ~300 | Signature, stability, specialization |
| `core/metrics.py` | ~80 | Entropy, gini, dead experts |
| `core/io.py` | ~100 | Trace reading/writing |
| `core/types.py` | ~80 | Data structures |
| `adapters/olmoe.py` | ~150 | OLMoE model adapter |
| `analysis/suite_analysis.py` | ~300 | Similarity, statistics, reports |
| `analysis/sanity_checks.py` | ~250 | All sanity check implementations |
| `production/health_monitor.py` | ~350 | Health reports, alerts |
| `production/batch_monitor.py` | ~100 | Batch processing |
| `production/export.py` | ~120 | Prometheus/JSON export |
| `viz/streamlit_app.py` | ~200 | Interactive dashboard |

### Data Files

| Directory | Files | Size | Description |
|-----------|-------|------|-------------|
| `prompts/` | 80 | ~40 KB | Input prompts (4 categories) |
| `traces_80/` | 80 | ~22 MB | Generated routing traces |
| `traces_mixed/` | 20 | ~5 MB | Mixed-style test traces |
| `reports_80/` | 10 | ~2 MB | Analysis outputs |
| `models/` | 1 | ~15 GB | Model weights (not in repo) |

### Trace File Format

Each trace is a JSONL file:

```jsonl
{"type": "meta", "meta": {"num_layers": 16, "num_experts": 64, "model_name": "OLMoE-1B-7B-0125-Instruct", ...}}
{"type": "step", "step": {"token_position": 0, "token_str": "Write", "step_type": "prompt", "topk_experts": [[1, 5, 3, ...], ...], "router_probs": [[0.15, 0.12, ...], ...]}}
{"type": "step", "step": {"token_position": 1, "token_str": " a", "step_type": "prompt", ...}}
...
{"type": "step", "step": {"token_position": 42, "token_str": "def", "step_type": "gen", ...}}
```

---

## Documentation

| Document | Description |
|----------|-------------|
| `README.md` | This file — project overview |
| `docs/FULL_DOCUMENTATION.md` | Complete technical documentation |
| `docs/INTERPRETATION_GUIDE.md` | Guide to interpreting metrics |
| `PLAN.md` | Strategic roadmap (4 tracks) |

---

## Version History

| Version | Changes |
|---------|---------|
| 0.1.0 | Basic trace generation |
| 0.2.0 | Routing signatures, stability metrics |
| 0.3.0 | Suite analysis, similarity matrix |
| 0.4.0 | Sanity checks (layer-wise, token-type, mixed-style) |
| 0.5.0 | Production health monitoring |
| 0.6.0 | Prometheus export, batch processing |
| **0.7.0** | Full documentation, 80-trace experiment |

---

## Future Work

See `PLAN.md` for strategic roadmap:

- **Track A:** Research Engine — checkpoint comparison, quantization effects, additional MoE models
- **Track B:** Production Debugger — real-time monitoring, alerting, Prometheus integration
- **Track C:** Open Source — pip package, additional model adapters, documentation
- **Track D:** Internal Infra — CPT analysis, LoRA routing, FSDP monitoring

---

## License

[License information here]

---

## Citation

If you use this work, please cite:

```bibtex
@software{moe-xray,
  title = {MoE-XRay: Mixture-of-Experts Routing Analysis Toolkit},
  year = {2026},
  note = {Demonstrates task-conditioned routing in OLMoE with large effect size (d=1.44)}
}
```
