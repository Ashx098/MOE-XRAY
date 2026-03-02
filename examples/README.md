# MoE-XRay Examples

This directory contains example scripts demonstrating how to use MoE-XRay.

## Quick Start

Make sure you have installed MoE-XRay and have the model downloaded:

```bash
pip install -e .
# Download model to models/OLMoE-1B-7B-0125-Instruct/
```

## Examples

### 01_basic_trace.py
Generate a routing trace for a single prompt.

```bash
python examples/01_basic_trace.py
```

**What you'll learn:**
- How to initialize the OLMoE adapter
- How to generate a trace with routing events
- How to save traces in JSONL format

---

### 02_routing_signatures.py
Compute and analyze routing signatures.

```bash
python examples/02_routing_signatures.py
```

**What you'll learn:**
- Computing 1024-dim routing signature vectors
- Routing stability metrics (hard and soft)
- Load balance metrics (Gini coefficient, entropy)
- Identifying dead experts

---

### 03_compare_signatures.py
Compare routing signatures across different traces.

```bash
python examples/03_compare_signatures.py
```

**What you'll learn:**
- Computing cosine similarity between signatures
- Euclidean distance for signature comparison
- Understanding within-category vs across-category similarity

---

### 04_health_monitoring.py
Use production health monitoring features.

```bash
python examples/04_health_monitoring.py
```

**What you'll learn:**
- Generating health reports for traces
- Detecting routing collapse
- Expert utilization analysis
- Prometheus metric export format
- Batch health summaries

---

### 05_specialization.py
Analyze expert specialization across categories.

```bash
python examples/05_specialization.py
```

**What you'll learn:**
- Computing expert specialization indices
- Identifying category-specific experts
- Understanding task-conditioned routing

---

## Using the CLI

All functionality is also available via the CLI:

```bash
# Generate trace
moexray trace --model models/OLMoE-1B-7B-0125-Instruct --prompt "..." --out trace.jsonl

# Compute metrics
moexray metrics trace.jsonl --stability
moexray metrics trace.jsonl --signature

# Health report
moexray health trace.jsonl --format json

# Batch analysis
moexray suite prompts/ --model models/OLMoE-1B-7B-0125-Instruct --out traces/
moexray analyze traces/ --out reports/

# Interactive visualization
moexray view trace.jsonl --port 8501

# Compare two traces
moexray compare trace1.jsonl trace2.jsonl --stats
moexray compare-view trace1.jsonl trace2.jsonl --port 8501

# Statistical validation
moexray classify traces/ --cv-folds 5
moexray validate-baselines traces/ --output validation.json
```

## Key Results

From 80 traces across 4 categories:

| Metric | Value |
|--------|-------|
| Within-category similarity | 0.844 ± 0.088 |
| Across-category similarity | 0.623 ± 0.169 |
| Cohen's d | **1.44** (LARGE) |
| Classifier accuracy | **92.5% ± 6.1%** |
| Macro F1 | **0.93** |

**Conclusion**: Routing signatures contain linearly separable task information.

## Data Requirements

Some examples require pre-generated trace data:

- `traces_80/` - 80 traces across 4 categories (code, math, story, factual)
- Generated using `moexray suite prompts/ ...`

To generate your own traces:

```bash
# Create prompt directories
mkdir -p prompts/code prompts/math prompts/story prompts/factual

# Add your prompts as .txt files
echo "Write a Python function to sort a list" > prompts/code/001.txt

# Generate traces
moexray suite prompts/ --model models/OLMoE-1B-7B-0125-Instruct --out traces/
```

## Troubleshooting

**CUDA out of memory:**
- Use 4-bit quantization (default)
- Reduce `--max-new` tokens
- Use smaller batch sizes

**Model not found:**
- Ensure model is downloaded to `models/OLMoE-1B-7B-0125-Instruct/`
- Or specify full path with `--model`

**Import errors:**
- Install in development mode: `pip install -e .`
- Check Python version: requires Python 3.10+
