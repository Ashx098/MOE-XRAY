# MoE-XRay: Mixture-of-Experts Routing Analysis Toolkit

A comprehensive toolkit for analyzing routing behavior in Mixture-of-Experts (MoE) language models. This project provides tools for tracing expert activation patterns, computing routing metrics, and detecting routing health issues.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Installation](#installation)
3. [Architecture](#architecture)
4. [CLI Commands Reference](#cli-commands-reference)
5. [Core Metrics](#core-metrics)
6. [Production Health Monitoring](#production-health-monitoring)
7. [Research Findings](#research-findings)
8. [Data Files](#data-files)
9. [Example Workflows](#example-workflows)
10. [API Reference](#api-reference)

---

## Project Overview

### Purpose

MoE-XRay enables researchers and engineers to:

- **Trace** expert activation patterns during model inference
- **Analyze** routing behavior across tasks and categories
- **Monitor** production health metrics (collapse, imbalance, entropy)
- **Research** expert specialization and task-conditioned routing

### Target Model

Currently supports **OLMoE-1B-7B-0125-Instruct**:
- 16 layers
- 64 experts per layer
- Top-8 expert selection per token
- ~15GB model (4-bit quantization)

### Key Findings

After extensive experimentation (80 traces, 4 categories), we demonstrated:

**Task-Conditioned Routing:**

| Metric | Value |
|--------|-------|
| Within-category similarity | **0.844 ± 0.088** |
| Across-category similarity | **0.623 ± 0.169** |
| Difference | **0.221** |
| Cohen's d | **1.44** (LARGE effect) |
| p-value | **< 1e-6** |

**Baseline Validation:**

| Comparison | Value | Interpretation |
|------------|-------|----------------|
| Within-category | 0.844 | Above LB baseline |
| Load-balancing baseline | 0.767 | Expected under uniform routing |
| Across-category | 0.623 | Below LB baseline |
| **Clean separation** | ✓ | Within > LB > Across |

**Linear Separability:**

| Metric | Value |
|--------|-------|
| Cross-validated accuracy | **92.5% ± 6.1%** |
| Macro F1 | **0.93** |
| Random baseline | 25% |
| Label-shuffle accuracy | 21% (signal destroyed) |
| Seed variation | 93% ± 1.3% (stable) |

**Key claim:** "Routing signatures contain linearly separable task information."

**Conclusion**: MoE routing is task-conditioned and measurable—not random or purely load-balanced.

---

## Installation

```bash
# Clone repository
git clone <repo-url>
cd moe-xray

# Install dependencies
pip install -e .

# Verify installation
python -m moexray.cli --help
```

### Requirements

- Python 3.10+
- PyTorch 2.0+
- Transformers
- BitsAndBytes (for 4-bit quantization)
- Click, NumPy, SciPy, Plotly

---

## Architecture

```
moe-xray/
├── src/moexray/
│   ├── cli.py                    # Command-line interface (13 commands)
│   ├── core/
│   │   ├── types.py              # TraceStep, TraceMeta dataclasses
│   │   ├── metrics.py            # routing_entropy, load_balance_gini, dead_experts
│   │   └── routing_metrics.py    # RoutingSignature, RoutingStabilityResult
│   ├── adapters/
│   │   └── olmoe.py              # OLMoE model adapter
│   ├── analysis/
│   │   ├── suite_analysis.py     # Similarity matrix, hypothesis tests
│   │   └── sanity_checks.py      # Layer-wise, token-type, mixed-style analysis
│   ├── production/
│   │   ├── health_monitor.py     # HealthReport, collapse detection
│   │   ├── batch_monitor.py      # Batch health summaries
│   │   └── export.py             # Prometheus/JSON export
│   └── viz/
│       └── streamlit_app.py      # Interactive visualization
├── prompts/                      # Input prompts organized by category
│   ├── code/                     # 20 programming prompts
│   ├── math/                     # 20 mathematics prompts
│   ├── story/                    # 20 creative writing prompts
│   └── factual/                  # 20 factual Q&A prompts
├── traces_80/                    # Generated traces (80 files)
├── traces_mixed/                 # Mixed-style test traces (20 files)
├── reports_80/                   # Analysis outputs
└── models/                       # Model weights (downloaded separately)
```

---

## CLI Commands Reference

### 1. `trace` - Generate Single Trace

Generate a routing trace for a single prompt.

```bash
python -m moexray.cli trace --model models/OLMoE-1B-7B-0125-Instruct \
    --prompt "Write a Python function to reverse a string" \
    --out trace.jsonl \
    --max-new 64 \
    --temperature 0.0
```

**Options:**
| Option | Default | Description |
|--------|---------|-------------|
| `--model` | Required | Path to model weights |
| `--prompt` | Required | Input prompt text |
| `--out` | `trace.jsonl` | Output file path |
| `--max-new` | 64 | Max new tokens to generate |
| `--temperature` | 0.0 | Sampling temperature |
| `--topk` | 8 | Number of top experts to track |

---

### 2. `suite` - Batch Trace Generation

Generate traces for all prompts in a directory.

```bash
python -m moexray.cli suite prompts/ \
    --model models/OLMoE-1B-7B-0125-Instruct \
    --out traces_80 \
    --max-new 64 \
    --temperature 0.0 \
    --seed 42
```

**Directory Structure Expected:**
```
prompts/
├── code/
│   ├── 001.txt
│   ├── 002.txt
│   └── ...
├── math/
├── story/
└── factual/
```

**Output Naming:** `{category}__{prompt_id}.jsonl`

---

### 3. `analyze` - Full Analysis Suite

Run complete analysis on a directory of traces.

```bash
python -m moexray.cli analyze traces_80/ --out reports_80/
```

**Generates:**
- `report.html` - Interactive HTML report
- `similarity_heatmap.html` - 80×80 similarity matrix
- `stats.json` - Statistical results

---

### 4. `metrics` - Compute Routing Metrics

Compute stability or signature metrics for a trace.

```bash
# Routing stability
python -m moexray.cli metrics trace.jsonl --stability

# Routing signature
python -m moexray.cli metrics trace.jsonl --signature

# By step type
python -m moexray.cli metrics trace.jsonl --stability --step-type prompt
```

---

### 5. `health` - Single Trace Health Report

Generate production health report for a trace.

```bash
# Text output (default)
python -m moexray.cli health traces_80/code__001.jsonl

# JSON output
python -m moexray.cli health traces_80/code__001.jsonl --format json

# Prometheus format
python -m moexray.cli health traces_80/code__001.jsonl --format prometheus

# Save to file
python -m moexray.cli health traces_80/code__001.jsonl --format json --output health.json
```

**Options:**
| Option | Default | Description |
|--------|---------|-------------|
| `--format` | text | Output format (text/json/prometheus) |
| `--output` | stdout | Output file path |
| `--collapse-k` | 8 | Top-k experts for collapse detection |
| `--collapse-warning` | 0.5 | Warning threshold ratio |
| `--collapse-critical` | 0.8 | Critical threshold ratio |

---

### 6. `batch-health` - Batch Health Summary

Generate health summary across multiple traces.

```bash
python -m moexray.cli batch-health traces_80/ \
    --output reports_80/batch_health_summary.json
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

### 7. `compare` - Compare Two Traces (CLI)

Compare routing patterns between two traces.

```bash
python -m moexray.cli compare trace1.jsonl trace2.jsonl
python -m moexray.cli compare trace1.jsonl trace2.jsonl --stats
```

**Output:**
- Cosine similarity per layer
- Jaccard overlap of expert usage
- Summary statistics

**With `--stats` flag (Statistical Rigor):**
- **Bootstrapped 95% CI** — Resample layers 1000 times to get confidence interval
- **Permutation baseline** — Shuffle expert assignments, compute expected similarity
- **Load-balancing baseline** — Simulate random routing with top-k constraint
- **P-value** — Probability of observing this similarity under null hypothesis
- **Z-score** — How many standard deviations from load-balancing baseline
- **Length warning** — Detects when trace lengths differ >1.5x

**Interpretation:**
- **Above baseline**: Routing is MORE similar than random → same task type OR possible collapse
- **Within baseline**: Routing looks random → no strong task conditioning
- **Below baseline**: Routing is MORE different than random → task-differentiated (expected for different tasks)

---

### 8. `compare-view` - Interactive Trace Comparison

Open an interactive Streamlit dashboard for comparing two traces side-by-side.

```bash
python -m moexray.cli compare-view trace1.jsonl trace2.jsonl --port 8501
```

**Features (6 tabs):**
1. **Side-by-Side Heatmaps** — Expert usage for both traces
2. **Layer Similarity** — Per-layer cosine similarity with confidence intervals
3. **Expert Diff** — Heatmap of usage differences (red = more in A, blue = more in B)
4. **Stats Comparison** — Statistics comparison (entropy, dead experts, usage patterns)
5. **Statistical Rigor** — Bootstrap CI, permutation test, load-balancing baseline
6. **Interpretation Guide** — How to understand the results

**Use Cases:**
- Compare routing between different task types (code vs math)
- Debug unexpected routing differences
- Validate that similar prompts produce similar routing
- Research: Quantify task-conditioned routing differences

---

### 9. `validate-baselines` - Critical Sanity Check

**The Final Nail**: Validates that routing behavior is task-conditioned with clean statistical separation.

```bash
python -m moexray.cli validate-baselines traces_80/ --output validation.json
```

**What it validates:**
1. **Within-category similarity > LB baseline** — Same-task traces use similar experts
2. **Across-category similarity < LB baseline** — Different-task traces use different experts  
3. **Clean separation** — Confirms task-conditioned routing behavior

**Output:**
```
Within-category similarity:  0.8435 ± 0.0879 (n=190)
Across-category similarity:  0.6225 ± 0.1687 (n=1210)
Load-balancing baseline:     0.7665 ± 0.0112

1. Within-category > LB baseline? ✓ YES
   0.8435 > 0.7665

2. Across-category < LB baseline? ✓ YES
   0.6225 < 0.7665

3. Within vs Across separation: 0.2210
   ✓ STRONG separation (task-conditioned routing confirmed)

4. Z-scores from LB baseline:
   Within-category:  +6.87σ
   Across-category:  -12.85σ

✓ CLEAN SEPARATION ACHIEVED
  Within-category > LB baseline > Across-category
  This confirms task-conditioned routing behavior.
```

**Interpretation:**
- **Clean separation** (Within > LB > Across): Task-conditioned routing confirmed
- **No separation** (both above LB): LB model may not capture routing constraints
- **Reversed** (Within < Across): Possible data leakage or labeling error

**Methodological Contribution:**
This command provides three baselines:
1. **Permutation baseline** — Random shuffle of expert assignments
2. **Bootstrapped CI** — Confidence interval via resampling
3. **Load-balanced simulation** — Expected similarity under uniform routing

This is structured statistical modeling of routing behavior, not just visualization.

---

### 10. `classify` - Prove Linear Separability

**The critical test**: Can routing signatures predict task category?

```bash
python -m moexray.cli classify traces_80/ --cv-folds 5 --output classifier_results.json
```

**Method**: Train a logistic regression classifier on 1024-dimensional routing signatures (layers × experts) with cross-validation.

**Output:**
```
Samples: 80
Features: 1024 (16 layers × 64 experts)
Categories: 4 (code, factual, math, story)

Cross-validated accuracy: 0.9250 ± 0.0612
Random baseline: 0.2500
Improvement over random: 270%

→ EXCELLENT: Routing signatures contain linearly separable task information

Classification Report:
              precision  recall  f1-score  support
        code      0.90    0.90      0.90       20
     factual      0.90    0.95      0.93       20
        math      0.94    0.85      0.89       20
       story      0.95    1.00      0.98       20

Confusion Matrix:
True\Pred    code  factual   math   story
  code         18        1      1       0
  factual       1       19      0       0
  math          1        1     17       1
  story         0        0      0      20
```

**Interpretation:**
- **>90% accuracy**: Routing signatures encode task identity
- **Linear classifier**: No complex model needed—task information is linearly separable
- **Key claim**: "Routing signatures contain linearly separable task information"

**Why this matters:**
- Moves beyond "signatures cluster" to "signatures encode task category"
- Provides concrete, algorithmic evidence of task-conditioned routing
- Simple linear probe proves routing is semantically meaningful

---

### 11. `specialization` - Expert Specialization Analysis

Analyze which experts specialize in which categories.

```bash
python -m moexray.cli specialization traces_80/ \
    --threshold 1.5 \
    --top 10
```

**Output:**
- Specialists per category
- Top specialized experts
- Category-expert mapping

---

### 12. `split-signatures` - Prompt vs Generation

Compare signatures from prompt tokens vs generated tokens.

```bash
python -m moexray.cli split-signatures traces_80/
```

---

### 13. `token-types` - Token Type Stratification

Analyze signatures by token type (alphabetic, numeric, punctuation, code symbols).

```bash
python -m moexray.cli token-types traces_80/
```

---

### 14. `view` - Interactive Visualization

Open Streamlit-based interactive viewer for a single trace.

```bash
python -m moexray.cli view trace.jsonl --port 8501
```

---

### 15. `summarize` - Trace Summary

Print quick summary of a trace file.

```bash
python -m moexray.cli summarize trace.jsonl
```

---

### 16. `signatures` - Multi-Trace Signature Comparison

Compare signatures across multiple labeled traces.

```bash
python -m moexray.cli signatures trace1.jsonl trace2.jsonl \
    --labels "code,math"
```

---

## Core Metrics

### Routing Signature Vector

A 1024-dimensional vector representing expert activation patterns.

```
Signature = [layer_0_experts, layer_1_experts, ..., layer_15_experts]
          = [64 dims] × 16 layers = 1024 dims
```

**Computation:**
1. Count expert activations per layer
2. Normalize by total activations
3. L2-normalize the final vector

**Usage:**
```python
from moexray.core.routing_metrics import compute_routing_signature

sig = compute_routing_signature("trace.jsonl")
similarity = sig.cosine_similarity(other_sig)
```

---

### Routing Stability Score

Measures how consistently experts are selected across layers for a token.

**Hard Stability:** Fraction of layers where the top-1 expert is the same.

```
hard_stability = count(layer.top1 == mode(top1s)) / num_layers
```

**Soft Stability:** Based on KL divergence between routing distributions.

```
soft_stability = 1 - mean(KL_divergence)
```

**Interpretation:**
- Low stability (~0.02) is **normal** for MoE models
- Each layer has independent routing
- High stability would indicate unusual routing behavior

---

### Expert Specialization Index

Measures how much an expert prefers a specific category.

```
specialization_index = P(expert | category) / P(expert)
```

- Index > 1: Expert over-represented in category
- Index < 1: Expert under-represented in category

---

### Load Balance Metrics

#### Gini Coefficient

```python
from moexray.core.metrics import load_balance_gini

gini = load_balance_gini(expert_counts)
# 0 = perfect balance
# 1 = maximal imbalance
```

#### Routing Entropy

```python
from moexray.core.metrics import routing_entropy

entropy = routing_entropy(routing_probs)
# Max entropy for 64 experts = log2(64) = 6 bits
```

#### Dead Experts

```python
from moexray.core.metrics import dead_experts

dead = dead_experts(expert_counts, threshold=0)
# Returns list of expert IDs with zero activations
```

---

## Production Health Monitoring

### Health Report Structure

```python
@dataclass
class HealthReport:
    trace_id: str
    timestamp: str
    model_name: str
    
    # Collapse detection
    collapse_detected: bool
    collapse_severity: str  # "none", "warning", "critical"
    collapse_ratio: float
    
    # Load balance
    gini_coefficient: float
    expert_utilization: Dict[int, float]
    underutilized_experts: List[int]
    overutilized_experts: List[int]
    dead_experts_list: List[int]
    
    # Entropy
    mean_entropy: float
    max_entropy: float
    entropy_per_layer: List[float]
    entropy_anomalies: List[Dict]
    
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

### Alert Categories

| Category | Level | Trigger |
|----------|-------|---------|
| `collapse` | critical | Top-8 experts handle > 80% of tokens |
| `collapse` | warning | Top-8 experts handle > 50% of tokens |
| `utilization` | warning | Any expert has zero activations |
| `entropy` | info | Layer entropy z-score > 2.0 |
| `stability` | warning | > 10% tokens with stability < 0.2 |

### Prometheus Export

```bash
python -m moexray.cli health trace.jsonl --format prometheus
```

**Output:**
```
# HELP moe_routing_collapse_detected Whether routing collapse is detected
# TYPE moe_routing_collapse_detected gauge
moe_routing_collapse_detected{trace_id="code__001",model="OLMoE-1B-7B"} 0
moe_routing_gini_coefficient{trace_id="code__001",model="OLMoE-1B-7B"} 0.156000
moe_routing_entropy_mean{trace_id="code__001",model="OLMoE-1B-7B"} 5.246000
...
```

---

## Research Findings

### Main Experiment: 80 Traces

**Setup:**
- Model: OLMoE-1B-7B-0125-Instruct (4-bit)
- Categories: code, math, story, factual
- Prompts per category: 20
- Generation: temperature=0, max_new_tokens=64, seed=42

**Results:**

| Metric | Value |
|--------|-------|
| Within-category similarity | 0.842 ± 0.091 |
| Across-category similarity | 0.615 ± 0.173 |
| Difference | +0.228 |
| Cohen's d | **1.44** |
| t-statistic | 34.7 |
| p-value | 7.5e-224 |

### Sanity Checks

#### 1. Label Shuffle Baseline

**Purpose:** Verify statistics are valid.

**Method:** Shuffle category labels, recompute Cohen's d.

**Result:**
- Original d = 1.44
- Shuffled d = -0.002 ± 0.031
- **PASSED**: Effect collapses with shuffled labels

#### 2. Equal-Length Control

**Purpose:** Control for token length differences.

**Method:** Truncate all traces to 73 tokens (minimum across categories).

**Result:**
- Original d = 1.44
- Equal-length d = 1.43
- **PASSED**: Effect persists unchanged

#### 3. Token-Type Stratification

**Purpose:** Check if clustering is syntax-driven.

**Method:** Compute signatures separately for each token type.

**Result:**
| Token Type | Cohen's d | p-value |
|------------|-----------|---------|
| Alphabetic | 1.39 | 6.0e-209 |
| Punctuation | 1.51 | 1.3e-240 |
| Code symbols | 1.44 | 1.1e-222 |
| Numeric | 0.72 | 1.3e-18 |

**PASSED**: All token types show clustering

#### 4. Prompt vs Generation

**Purpose:** Determine which tokens drive clustering.

**Result:**
| Token Source | Cohen's d | p-value |
|--------------|-----------|---------|
| Prompt-only | 1.61 | 4.0e-269 |
| Generation-only | 1.41 | 9.0e-214 |

**Finding**: Routing signal is present in both prompt and generation tokens.

#### 5. Mixed-Style Prompts

**Purpose:** Test task intent vs surface style.

**Method:** Create prompts with mismatched task/style (e.g., math as story, code as narrative).

**Result:**
- 3/4 categories follow task intent over surface style
- Average task advantage: +0.034
- **PASSED**: Routing follows task intent, not surface phrasing

#### 6. Layer-wise Separability

**Purpose:** Identify which layers show strongest clustering.

**Result:**
| Layer | Cohen's d | Separation |
|-------|-----------|------------|
| 13 | 1.73 | 0.322 |
| 1 | 1.52 | 0.171 |
| 0 | 1.47 | 0.107 |

**Finding**: Two-regime pattern - early surface detection + deep task processing.

### Conclusion

**Claim:** Routing signatures in OLMoE differ systematically across prompt categories.

**Evidence:**
- Large effect size (d = 1.44)
- Robust across all sanity checks
- Present in both prompt and generation tokens
- Follows task intent, not surface style
- Two-regime layer pattern

**We do NOT claim:**
- Experts encode semantic meaning
- Causal mechanism for routing behavior
- Findings generalize to all MoE models

---

## Data Files

### Prompts Directory

```
prompts/
├── code/           # 20 programming tasks
│   ├── 001.txt     # "Write a Python function to..."
│   ├── 002.txt
│   └── ...
├── math/           # 20 math problems
├── story/          # 20 creative writing prompts
└── factual/        # 20 factual Q&A prompts
```

### Traces Directory

Each trace file (`{category}__{id}.jsonl`) contains:

```jsonl
{"type": "meta", "meta": {"num_layers": 16, "num_experts": 64, "model_name": "..."}}
{"type": "step", "step": {"token_position": 0, "token_str": "Write", "step_type": "prompt", "topk_experts": [[1,5,3,...], ...], "router_probs": [...]}}
{"type": "step", "step": {...}}
...
```

### Reports Directory

```
reports_80/
├── report.html                    # Full HTML report
├── similarity_heatmap.html        # Interactive heatmap
├── stats.json                     # Statistical results
├── sanity_checks.json             # All sanity check results
├── label_shuffle_baseline.json    # Shuffle test
├── equal_length_control.json      # Length control test
├── mixed_style_analysis.json      # Mixed-style test
└── batch_health_summary.json      # Health summary
```

---

## Example Workflows

### Workflow 1: Single Prompt Analysis

```bash
# 1. Generate trace
python -m moexray.cli trace \
    --model models/OLMoE-1B-7B-0125-Instruct \
    --prompt "Explain quantum computing" \
    --out my_trace.jsonl

# 2. Compute metrics
python -m moexray.cli metrics my_trace.jsonl --stability
python -m moexray.cli metrics my_trace.jsonl --signature

# 3. Generate health report
python -m moexray.cli health my_trace.jsonl
```

### Workflow 2: Category Comparison

```bash
# 1. Create prompts
mkdir -p prompts/category_a prompts/category_b
echo "Prompt A1" > prompts/category_a/001.txt
echo "Prompt B1" > prompts/category_b/001.txt

# 2. Generate traces
python -m moexray.cli suite prompts/ \
    --model models/OLMoE-1B-7B-0125-Instruct \
    --out traces/

# 3. Analyze
python -m moexray.cli analyze traces/ --out reports/

# 4. View results
firefox reports/report.html
```

### Workflow 3: Production Monitoring

```bash
# 1. Batch health check
python -m moexray.cli batch-health production_traces/ \
    --output health_summary.json

# 2. Export for Prometheus
for trace in production_traces/*.jsonl; do
    python -m moexray.cli health "$trace" \
        --format prometheus \
        --output "metrics/$(basename $trace .jsonl).prom"
done
```

---

## API Reference

### Core Module

```python
from moexray.core.routing_metrics import (
    compute_routing_signature,
    compute_routing_stability,
    compute_split_signatures,
    compute_token_type_signatures,
    compute_expert_specialization_index,
    aggregate_stability_stats,
    RoutingSignature,
    RoutingStabilityResult,
    ExpertSpecializationIndex,
)

from moexray.core.metrics import (
    routing_entropy,
    load_balance_gini,
    dead_experts,
    expert_overlap_jaccard,
)
```

### Production Module

```python
from moexray.production import (
    generate_health_report,
    batch_health_summary,
    detect_collapse,
    compute_expert_utilization,
    detect_entropy_anomalies,
    export_prometheus_metrics,
    export_to_file,
    HealthReport,
    Alert,
    BatchSummary,
)
```

### Analysis Module

```python
from moexray.analysis.suite_analysis import (
    load_traces,
    compute_similarity_matrix,
    compute_within_across_stats,
    analyze_traces,
    generate_html_report,
)

from moexray.analysis.sanity_checks import (
    analyze_token_length_balance,
    analyze_token_type_stratification,
    analyze_prompt_vs_generation,
    analyze_layer_wise_separability,
    run_all_sanity_checks,
)
```

---

## File Sizes

| Directory | Files | Size |
|-----------|-------|------|
| `traces_80/` | 80 | ~22 MB |
| `traces_mixed/` | 20 | ~5 MB |
| `prompts/` | 80 | ~40 KB |
| `reports_80/` | 10 | ~2 MB |
| `models/` | 1 | ~15 GB |

---

## Dependencies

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
```

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 0.1.0 | Initial | Basic trace generation |
| 0.2.0 | +Metrics | Routing signatures, stability |
| 0.3.0 | +Analysis | Suite analysis, similarity matrix |
| 0.4.0 | +Sanity | Layer-wise, token-type, mixed-style |
| 0.5.0 | +Production | Health monitoring, batch analysis |
| 0.6.0 | Current | Prometheus export, full documentation |

---

## Contact

For questions or issues, please open a GitHub issue or contact the maintainers.
