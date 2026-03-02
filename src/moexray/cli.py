"""CLI entry point for moexray commands."""

import json
import subprocess
import webbrowser
from pathlib import Path

import click
import numpy as np


@click.group()
def main():
    """MoE-Xray: MoE routing tracer + visualizer."""
    pass


@main.command()
@click.option("--model", default="models/OLMoE-1B-7B-0125-Instruct", help="Model path")
@click.option("--prompt", required=True, help="Input prompt")
@click.option("--out", default="trace.jsonl", help="Output trace file")
@click.option("--max-new", default=32, help="Max new tokens")
@click.option("--temperature", default=0.0, help="Sampling temperature")
@click.option("--topk", default=8, help="Top-k experts to record")
def trace(model: str, prompt: str, out: str, max_new: int, temperature: float, topk: int):
    """Generate a routing trace for a prompt."""
    import torch
    import torch.nn.functional as F
    from dataclasses import dataclass, asdict
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    @dataclass
    class TraceMeta:
        model_id: str
        revision: str
        dtype: str
        quant: str
        device: str
        max_new_tokens: int
        temperature: float
        top_k_experts: int
        prompt: str
        num_layers: int
        num_experts: int
        prompt_tokens: int
        trace_version: str = "1.1"

    @dataclass
    class RoutingStep:
        step_type: str
        step_index: int
        token_position: int
        token_id: int
        token_str: str
        topk_experts: list
        topk_probs: list

    click.echo(f"Loading model: {model}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    qconf = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    model_obj = AutoModelForCausalLM.from_pretrained(
        model,
        device_map="auto",
        torch_dtype="auto",
        attn_implementation="sdpa",
        quantization_config=qconf,
    )
    model_obj.eval()

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model_obj.device)
    attn_mask = inputs.get("attention_mask")
    if attn_mask is not None:
        attn_mask = attn_mask.to(model_obj.device)

    prompt_token_count = input_ids.shape[1]

    with torch.no_grad():
        out_obj = model_obj(
            input_ids=input_ids,
            attention_mask=attn_mask,
            output_router_logits=True,
            return_dict=True,
            use_cache=True,
        )

    router_logits_layers = out_obj.router_logits
    num_layers = len(router_logits_layers)
    num_experts = router_logits_layers[0].shape[-1] if router_logits_layers else 64

    meta = TraceMeta(
        model_id=model,
        revision="",
        dtype=str(next(model_obj.parameters()).dtype),
        quant="bnb4-nf4",
        device=device,
        max_new_tokens=max_new,
        temperature=temperature,
        top_k_experts=topk,
        prompt=prompt,
        num_layers=num_layers,
        num_experts=num_experts,
        prompt_tokens=prompt_token_count,
    )

    toks = [tokenizer.decode([tid]) for tid in input_ids[0].tolist()]
    out_path = Path(out)

    with out_path.open("w") as f:
        f.write(json.dumps({"type": "meta", "meta": asdict(meta)}) + "\n")

        for t in range(prompt_token_count):
            topk_experts_by_layer = []
            topk_probs_by_layer = []
            for layer_logits in router_logits_layers:
                logits_t = layer_logits[t, :] if layer_logits.dim() == 2 else layer_logits[0, t, :]
                probs_t = F.softmax(logits_t, dim=-1)
                vals, idx = torch.topk(probs_t, k=min(topk, probs_t.numel()))
                topk_experts_by_layer.append(idx.cpu().tolist())
                topk_probs_by_layer.append(vals.cpu().tolist())

            step = RoutingStep(
                step_type="prompt",
                step_index=t,
                token_position=t,
                token_id=int(input_ids[0, t].item()),
                token_str=toks[t],
                topk_experts=topk_experts_by_layer,
                topk_probs=topk_probs_by_layer,
            )
            f.write(json.dumps({"type": "step", "step": asdict(step)}) + "\n")

        cur_ids = input_ids
        for i in range(max_new):
            with torch.no_grad():
                out_i = model_obj(
                    input_ids=cur_ids,
                    attention_mask=attn_mask,
                    output_router_logits=True,
                    return_dict=True,
                    use_cache=False,
                )

            if out_i.router_logits is None or len(out_i.router_logits) == 0:
                break

            next_logits = out_i.logits[:, -1, :]
            if temperature <= 0:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            token_id = int(next_id[0, 0].item())
            token_str = tokenizer.decode([token_id])

            topk_experts_by_layer = []
            topk_probs_by_layer = []
            for layer_logits in out_i.router_logits:
                logits_t = (
                    layer_logits[-1, :] if layer_logits.dim() == 2 else layer_logits[0, -1, :]
                )
                probs_t = F.softmax(logits_t, dim=-1)
                vals, idx = torch.topk(probs_t, k=min(topk, probs_t.numel()))
                topk_experts_by_layer.append(idx.cpu().tolist())
                topk_probs_by_layer.append(vals.cpu().tolist())

            step = RoutingStep(
                step_type="gen",
                step_index=i,
                token_position=prompt_token_count + i,
                token_id=token_id,
                token_str=token_str,
                topk_experts=topk_experts_by_layer,
                topk_probs=topk_probs_by_layer,
            )
            f.write(json.dumps({"type": "step", "step": asdict(step)}) + "\n")

            cur_ids = torch.cat([cur_ids, next_id.to(cur_ids.device)], dim=1)
            if attn_mask is not None:
                attn_mask = torch.cat(
                    [attn_mask, torch.ones_like(next_id, device=attn_mask.device)], dim=1
                )

    click.echo(f"Wrote trace to: {out_path.resolve()}")


@main.command()
@click.argument("trace_file", type=click.Path(exists=True))
def summarize(trace_file: str):
    """Print summary of a trace file."""
    from .scripts.summarize import print_summary

    print_summary(Path(trace_file))


@main.command()
@click.argument("trace_file", type=click.Path(exists=True))
@click.option("--port", default=8501, help="Streamlit port")
def view(trace_file: str, port: int):
    """Open Streamlit viewer for a trace file."""
    viz_path = Path(__file__).parent / "viz" / "streamlit_app.py"

    import os

    os.environ["MOEXRAY_TRACE_FILE"] = trace_file

    click.echo(f"Starting Streamlit on port {port}...")
    subprocess.run(
        ["streamlit", "run", str(viz_path), "--server.port", str(port)],
        cwd=Path(__file__).parent.parent.parent,
    )


@main.command()
@click.argument("trace_a", type=click.Path(exists=True))
@click.argument("trace_b", type=click.Path(exists=True))
@click.option("--port", default=8501, help="Streamlit port")
def compare_view(trace_a: str, trace_b: str, port: int):
    """Open Streamlit comparison viewer for two trace files."""
    viz_path = Path(__file__).parent / "viz" / "compare_app.py"

    import os

    os.environ["MOEXRAY_TRACE_A"] = trace_a
    os.environ["MOEXRAY_TRACE_B"] = trace_b

    click.echo(f"Starting Streamlit comparison on port {port}...")
    click.echo(f"  Trace A: {trace_a}")
    click.echo(f"  Trace B: {trace_b}")
    subprocess.run(
        ["streamlit", "run", str(viz_path), "--server.port", str(port)],
        cwd=Path(__file__).parent.parent.parent,
    )


@main.command()
@click.argument("trace_a", type=click.Path(exists=True))
@click.argument("trace_b", type=click.Path(exists=True))
@click.option("--stats", is_flag=True, help="Include statistical rigor (bootstrap CI, baselines)")
def compare(trace_a: str, trace_b: str, stats: bool):
    """Compare two trace files (CLI output)."""
    from collections import defaultdict

    def load_counts_and_meta(path):
        counts = None
        meta = None
        num_tokens = 0
        with open(path) as f:
            for line in f:
                obj = json.loads(line)
                if obj["type"] == "meta":
                    meta = obj["meta"]
                    num_experts = obj["meta"]["num_experts"]
                    num_layers = obj["meta"]["num_layers"]
                    counts = np.zeros((num_layers, num_experts), dtype=int)
                else:
                    num_tokens += 1
                    step = obj["step"]
                    for li, experts in enumerate(step["topk_experts"]):
                        for e in experts:
                            counts[li, e] += 1
        return counts, meta, num_tokens

    a, meta_a, tokens_a = load_counts_and_meta(trace_a)
    b, meta_b, tokens_b = load_counts_and_meta(trace_b)

    click.echo(f"Comparing: {trace_a} vs {trace_b}")
    click.echo("-" * 50)

    a_norm = a / (a.sum(axis=1, keepdims=True) + 1e-9)
    b_norm = b / (b.sum(axis=1, keepdims=True) + 1e-9)

    cosine_sims = []
    for li in range(a.shape[0]):
        sim = np.dot(a_norm[li], b_norm[li]) / (
            np.linalg.norm(a_norm[li]) * np.linalg.norm(b_norm[li]) + 1e-9
        )
        cosine_sims.append(sim)

    mean_sim = np.mean(cosine_sims)
    click.echo(f"Mean cosine similarity (per layer): {mean_sim:.4f}")
    click.echo(f"Min cosine similarity: {np.min(cosine_sims):.4f} (layer {np.argmin(cosine_sims)})")
    click.echo(f"Max cosine similarity: {np.max(cosine_sims):.4f} (layer {np.argmax(cosine_sims)})")

    a_top1 = set(zip(*np.where(a > 0)))
    b_top1 = set(zip(*np.where(b > 0)))
    jaccard = len(a_top1 & b_top1) / (len(a_top1 | b_top1) + 1e-9)
    click.echo(f"Jaccard overlap (expert usage): {jaccard:.4f}")

    if stats:
        click.echo("\n" + "=" * 50)
        click.echo("STATISTICAL RIGOR")
        click.echo("=" * 50)

        length_ratio = max(tokens_a, tokens_b) / min(tokens_a, tokens_b)
        if length_ratio > 1.5:
            click.echo(
                f"\n⚠️  WARNING: Length mismatch ({tokens_a} vs {tokens_b} tokens, {length_ratio:.1f}x)"
            )
            click.echo("   Cosine similarity may be inflated. Consider normalization.")

        click.echo("\n📊 Bootstrapped Confidence Interval (1000 iterations):")
        n_bootstrap = 1000
        bootstrap_means = []
        for _ in range(n_bootstrap):
            indices = np.random.choice(len(cosine_sims), size=len(cosine_sims), replace=True)
            bootstrap_means.append(np.mean(np.array(cosine_sims)[indices]))
        bootstrap_means = np.array(bootstrap_means)
        ci_low = np.percentile(bootstrap_means, 2.5)
        ci_high = np.percentile(bootstrap_means, 97.5)
        click.echo(f"   95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
        click.echo(f"   Std: {np.std(bootstrap_means):.4f}")

        click.echo("\n🎲 Permutation Baseline (500 permutations):")
        n_perm = 500
        permuted_sims = []
        for _ in range(n_perm):
            perm_sims = []
            for li in range(a.shape[0]):
                a_shuffled = np.random.permutation(a_norm[li])
                sim = np.dot(a_shuffled, b_norm[li]) / (
                    np.linalg.norm(a_shuffled) * np.linalg.norm(b_norm[li]) + 1e-9
                )
                perm_sims.append(sim)
            permuted_sims.append(np.mean(perm_sims))
        permuted_sims = np.array(permuted_sims)
        p_value = np.mean(permuted_sims >= mean_sim)
        click.echo(
            f"   Random baseline: {np.mean(permuted_sims):.4f} ± {np.std(permuted_sims):.4f}"
        )
        click.echo(f"   P-value: {p_value:.4f}")
        if p_value < 0.001:
            click.echo("   → Highly significant (p < 0.001)")
        elif p_value < 0.01:
            click.echo("   → Significant (p < 0.01)")
        elif p_value < 0.05:
            click.echo("   → Marginally significant (p < 0.05)")
        else:
            click.echo("   → Not significant (p >= 0.05)")

        click.echo("\n⚖️  Load-Balancing Baseline (200 simulations):")
        num_layers = a.shape[0]
        num_experts = a.shape[1]
        top_k = meta_a.get("top_k", 8) if meta_a else 8

        sim_sims = []
        for _ in range(200):
            sim_a = np.zeros((num_layers, num_experts))
            sim_b = np.zeros((num_layers, num_experts))
            events_per_layer_a = (tokens_a * top_k) // num_layers
            events_per_layer_b = (tokens_b * top_k) // num_layers
            for li in range(num_layers):
                for _ in range(events_per_layer_a):
                    experts = np.random.choice(num_experts, size=top_k, replace=False)
                    sim_a[li, experts] += 1
                for _ in range(events_per_layer_b):
                    experts = np.random.choice(num_experts, size=top_k, replace=False)
                    sim_b[li, experts] += 1
            sim_a_norm = sim_a / (sim_a.sum(axis=1, keepdims=True) + 1e-9)
            sim_b_norm = sim_b / (sim_b.sum(axis=1, keepdims=True) + 1e-9)
            layer_sims = []
            for li in range(num_layers):
                s = np.dot(sim_a_norm[li], sim_b_norm[li]) / (
                    np.linalg.norm(sim_a_norm[li]) * np.linalg.norm(sim_b_norm[li]) + 1e-9
                )
                layer_sims.append(s)
            sim_sims.append(np.mean(layer_sims))
        sim_sims = np.array(sim_sims)
        lb_mean = np.mean(sim_sims)
        lb_std = np.std(sim_sims)
        z_score = (mean_sim - lb_mean) / (lb_std + 1e-9)

        click.echo(f"   Expected under random LB: {lb_mean:.4f} ± {lb_std:.4f}")
        click.echo(f"   Z-score: {z_score:.2f}σ")

        if mean_sim > np.percentile(sim_sims, 97.5):
            click.echo("   → ABOVE baseline: Similar routing patterns (same task type or collapse)")
        elif mean_sim < np.percentile(sim_sims, 2.5):
            click.echo("   → BELOW baseline: Different routing (task-conditioned)")
        else:
            click.echo("   → WITHIN baseline: Random-like routing")

        click.echo("\n" + "=" * 50)


@main.command()
@click.argument("trace_file", type=click.Path(exists=True))
@click.option("--stability", is_flag=True, help="Compute routing stability")
@click.option("--signature", is_flag=True, help="Compute routing signature")
@click.option("--step-type", type=click.Choice(["prompt", "gen"]), help="Filter by step type")
def metrics(trace_file: str, stability: bool, signature: bool, step_type: str):
    """Compute routing metrics for a trace file."""
    from .core.routing_metrics import (
        compute_routing_stability,
        compute_routing_signature,
        aggregate_stability_stats,
    )
    from pathlib import Path

    path = Path(trace_file)

    if stability or not signature:
        # Default to stability if nothing specified
        click.echo("Computing routing stability...")
        results = compute_routing_stability(path, step_type=step_type)
        stats = aggregate_stability_stats(results)

        click.echo("\nRouting Stability Analysis")
        click.echo("=" * 50)
        click.echo(f"Tokens analyzed: {stats['tokens_analyzed']}")
        click.echo(f"\nHARD STABILITY (top-1 expert matches):")
        click.echo(f"  Mean: {stats['hard']['mean']:.4f}")
        click.echo(f"  Std:  {stats['hard']['std']:.4f}")
        click.echo(f"  Range: {stats['hard']['min']:.4f} - {stats['hard']['max']:.4f}")
        click.echo(f"  High (>0.8): {stats['high_hard_stability']} tokens")
        click.echo(f"  Low  (<0.2): {stats['low_hard_stability']} tokens")

        click.echo(f"\nSOFT STABILITY (KL divergence based):")
        click.echo(f"  Mean: {stats['soft']['mean']:.4f}")
        click.echo(f"  Std:  {stats['soft']['std']:.4f}")
        click.echo(f"  Range: {stats['soft']['min']:.4f} - {stats['soft']['max']:.4f}")
        click.echo(f"  High (>0.8): {stats['high_soft_stability']} tokens")
        click.echo(f"  Low  (<0.2): {stats['low_soft_stability']} tokens")

        # Show examples
        click.echo("\nTop 5 Most Stable Tokens (HARD):")
        sorted_hard = sorted(results, key=lambda x: x.hard_stability, reverse=True)
        for r in sorted_hard[:5]:
            click.echo(f"  Pos {r.token_position}: '{r.token_str}' = {r.hard_stability:.4f}")

        click.echo("\nTop 5 Most Stable Tokens (SOFT):")
        sorted_soft = sorted(results, key=lambda x: x.soft_stability, reverse=True)
        for r in sorted_soft[:5]:
            avg_kl = np.mean(r.kl_divergences) if r.kl_divergences else 0
            click.echo(
                f"  Pos {r.token_position}: '{r.token_str}' = {r.soft_stability:.4f} (avg KL={avg_kl:.3f})"
            )

    if signature:
        click.echo("\nComputing routing signature...")
        sig = compute_routing_signature(path, normalize=True, step_type=step_type)
        click.echo(
            f"Signature dimensions: {sig.vector.shape[0]} ({sig.num_layers} layers × {sig.num_experts} experts)"
        )
        click.echo(f"Normalized: {sig.normalized}")
        click.echo(f"L2 norm: {np.linalg.norm(sig.vector):.4f}")
        click.echo(f"Non-zero elements: {np.count_nonzero(sig.vector)} / {len(sig.vector)}")


@main.command()
@click.argument("trace_files", nargs=-1, required=True)
@click.option("--labels", help="Comma-separated labels for each trace")
def signatures(trace_files: tuple, labels: str):
    """Compare routing signatures across multiple traces."""
    from .core.routing_metrics import compute_routing_signature, compare_signatures
    from pathlib import Path

    paths = [Path(f) for f in trace_files]
    label_list = labels.split(",") if labels else [f"Trace {i + 1}" for i in range(len(paths))]

    if len(label_list) != len(paths):
        click.echo("Error: Number of labels must match number of traces")
        return

    click.echo("Computing signatures...")
    signatures = [compute_routing_signature(p, normalize=True) for p in paths]

    click.echo("\nSignature Comparison Matrix")
    click.echo("=" * 60)

    # Print header
    header = " " * 15 + " | " + " | ".join(f"{l:>12}" for l in label_list)
    click.echo(header)
    click.echo("-" * len(header))

    # Print similarity matrix
    for i, (sig_a, label_a) in enumerate(zip(signatures, label_list)):
        row = [f"{label_a:>15}"]
        for j, (sig_b, label_b) in enumerate(zip(signatures, label_list)):
            if i == j:
                row.append("      1.0000")
            elif i < j:
                sim = sig_a.cosine_similarity(sig_b)
                row.append(f"      {sim:.4f}")
            else:
                row.append("            ")
        click.echo(" | ".join(row))

    click.echo("\nCosine similarity: 1.0 = identical routing, 0.0 = completely different")


@main.command()
@click.argument("prompts_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--model", default="models/OLMoE-1B-7B-0125-Instruct", help="Model path")
@click.option("--out", default="traces_analysis", help="Output directory for traces")
@click.option("--max-new", default=64, help="Max new tokens (fixed for experiment)")
@click.option("--temperature", default=0.0, help="Sampling temperature (0=greedy)")
@click.option("--seed", default=42, help="Random seed for reproducibility")
@click.option("--category", help="Category label (auto-detected from path if not specified)")
@click.option("--meta-out", help="Path to save run metadata JSON")
def suite(
    prompts_dir: str,
    model: str,
    out: str,
    max_new: int,
    temperature: float,
    seed: int,
    category: str,
    meta_out: str,
):
    """Run batch trace generation on prompt suite.

    Processes all .txt files in prompts_dir recursively.
    Output traces named: {category}__{prompt_id}.jsonl
    """
    import json
    from pathlib import Path
    import os
    import torch

    prompts_path = Path(prompts_dir)
    output_path = Path(out)
    output_path.mkdir(parents=True, exist_ok=True)

    # Determine category from path or argument
    if category is None:
        category = prompts_path.name if prompts_path.name else "uncategorized"

    # Find all prompt files
    prompt_files = sorted(prompts_path.glob("*.txt"))
    if not prompt_files:
        click.echo(f"Error: No .txt files found in {prompts_dir}")
        return

    click.echo(f"Found {len(prompt_files)} prompt files")
    click.echo(f"Model: {model}")
    click.echo(f"Max new tokens: {max_new}")
    click.echo(f"Temperature: {temperature}")
    click.echo(f"Seed: {seed}")
    click.echo("-" * 60)

    # Set seed for reproducibility
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Load model once
    click.echo("Loading model...")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import torch.nn.functional as F
    from dataclasses import dataclass, asdict

    @dataclass
    class TraceMeta:
        model_id: str
        revision: str
        dtype: str
        quant: str
        device: str
        max_new_tokens: int
        temperature: float
        top_k_experts: int
        prompt: str
        num_layers: int
        num_experts: int
        prompt_tokens: int
        trace_version: str = "1.1"
        seed: int = 42
        category: str = ""
        prompt_id: str = ""

    @dataclass
    class RoutingStep:
        step_type: str
        step_index: int
        token_position: int
        token_id: int
        token_str: str
        topk_experts: list
        topk_probs: list

    device = "cuda" if torch.cuda.is_available() else "cpu"
    qconf = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    model_obj = AutoModelForCausalLM.from_pretrained(
        model,
        device_map="auto",
        torch_dtype="auto",
        attn_implementation="sdpa",
        quantization_config=qconf,
    )
    model_obj.eval()

    # Get model dimensions from first forward pass
    with torch.no_grad():
        test_out = model_obj(
            input_ids=torch.tensor([[1]]).to(model_obj.device),
            output_router_logits=True,
            return_dict=True,
        )
        num_layers = len(test_out.router_logits)
        num_experts = test_out.router_logits[0].shape[-1] if test_out.router_logits else 64

    click.echo(f"Model loaded: {num_layers} layers, {num_experts} experts")
    click.echo("-" * 60)

    # Process each prompt
    trace_files = []
    for i, prompt_file in enumerate(prompt_files, 1):
        # Use the pre-determined category, extract prompt ID from filename
        prompt_id = prompt_file.stem

        # Read prompt
        prompt_text = prompt_file.read_text().strip()

        click.echo(f"[{i}/{len(prompt_files)}] {category}/{prompt_id}: {prompt_text[:50]}...")

        # Generate trace
        inputs = tokenizer(prompt_text, return_tensors="pt")
        input_ids = inputs["input_ids"].to(model_obj.device)
        attn_mask = inputs.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(model_obj.device)

        prompt_token_count = input_ids.shape[1]

        with torch.no_grad():
            out_obj = model_obj(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_router_logits=True,
                return_dict=True,
                use_cache=True,
            )

        router_logits_layers = out_obj.router_logits

        meta = TraceMeta(
            model_id=model,
            revision="",
            dtype=str(next(model_obj.parameters()).dtype),
            quant="bnb4-nf4",
            device=device,
            max_new_tokens=max_new,
            temperature=temperature,
            top_k_experts=8,
            prompt=prompt_text,
            num_layers=num_layers,
            num_experts=num_experts,
            prompt_tokens=prompt_token_count,
            seed=seed,
            category=category,
            prompt_id=prompt_id,
        )

        toks = [tokenizer.decode([tid]) for tid in input_ids[0].tolist()]
        trace_file = output_path / f"{category}__{prompt_id}.jsonl"

        with trace_file.open("w") as f:
            f.write(json.dumps({"type": "meta", "meta": asdict(meta)}) + "\n")

            # Prompt pass
            for t in range(prompt_token_count):
                topk_experts_by_layer = []
                topk_probs_by_layer = []
                for layer_logits in router_logits_layers:
                    logits_t = (
                        layer_logits[t, :] if layer_logits.dim() == 2 else layer_logits[0, t, :]
                    )
                    probs_t = F.softmax(logits_t, dim=-1)
                    vals, idx = torch.topk(probs_t, k=8)
                    topk_experts_by_layer.append(idx.cpu().tolist())
                    topk_probs_by_layer.append(vals.cpu().tolist())

                step = RoutingStep(
                    step_type="prompt",
                    step_index=t,
                    token_position=t,
                    token_id=int(input_ids[0, t].item()),
                    token_str=toks[t],
                    topk_experts=topk_experts_by_layer,
                    topk_probs=topk_probs_by_layer,
                )
                f.write(json.dumps({"type": "step", "step": asdict(step)}) + "\n")

            # Generation pass
            cur_ids = input_ids
            for gen_idx in range(max_new):
                with torch.no_grad():
                    out_i = model_obj(
                        input_ids=cur_ids,
                        attention_mask=attn_mask,
                        output_router_logits=True,
                        return_dict=True,
                        use_cache=False,
                    )

                if out_i.router_logits is None or len(out_i.router_logits) == 0:
                    break

                next_logits = out_i.logits[:, -1, :]
                if temperature <= 0:
                    next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    probs = F.softmax(next_logits / temperature, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)

                token_id = int(next_id[0, 0].item())
                token_str = tokenizer.decode([token_id])

                topk_experts_by_layer = []
                topk_probs_by_layer = []
                for layer_logits in out_i.router_logits:
                    logits_t = (
                        layer_logits[-1, :] if layer_logits.dim() == 2 else layer_logits[0, -1, :]
                    )
                    probs_t = F.softmax(logits_t, dim=-1)
                    vals, idx = torch.topk(probs_t, k=8)
                    topk_experts_by_layer.append(idx.cpu().tolist())
                    topk_probs_by_layer.append(vals.cpu().tolist())

                step = RoutingStep(
                    step_type="gen",
                    step_index=gen_idx,
                    token_position=prompt_token_count + gen_idx,
                    token_id=token_id,
                    token_str=token_str,
                    topk_experts=topk_experts_by_layer,
                    topk_probs=topk_probs_by_layer,
                )
                f.write(json.dumps({"type": "step", "step": asdict(step)}) + "\n")

                cur_ids = torch.cat([cur_ids, next_id.to(cur_ids.device)], dim=1)
                if attn_mask is not None:
                    attn_mask = torch.cat(
                        [attn_mask, torch.ones_like(next_id, device=attn_mask.device)], dim=1
                    )

        trace_files.append(str(trace_file))
        click.echo(f"  → {trace_file}")

    click.echo("-" * 60)
    click.echo(f"Generated {len(trace_files)} traces in {output_path}")

    # Save metadata
    if meta_out:
        run_meta = {
            "model": model,
            "num_traces": len(trace_files),
            "max_new_tokens": max_new,
            "temperature": temperature,
            "seed": seed,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "trace_files": trace_files,
            "categories": list(set(Path(f).stem.split("__")[0] for f in trace_files)),
        }
        with open(meta_out, "w") as f:
            json.dump(run_meta, f, indent=2)
        click.echo(f"Run metadata saved to {meta_out}")


@main.command()
@click.argument("traces_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--threshold", default=1.5, help="Specialization threshold (ratio)")
@click.option("--top", default=10, help="Number of top specialists to show")
def specialization(traces_dir: str, threshold: float, top: int):
    """Analyze expert specialization across prompt categories."""
    from .core.routing_metrics import analyze_specialization
    from pathlib import Path
    import json

    traces_path = Path(traces_dir)

    # Find all trace files and extract categories
    trace_files = sorted(traces_path.glob("*.jsonl"))
    if not trace_files:
        click.echo(f"Error: No trace files found in {traces_dir}")
        return

    labels = []
    for trace_file in trace_files:
        parts = trace_file.stem.split("__")
        category = parts[0] if len(parts) >= 2 else "unknown"
        labels.append(category)

    click.echo(f"Analyzing {len(trace_files)} traces across {len(set(labels))} categories...")
    click.echo(f"Categories: {', '.join(sorted(set(labels)))}")
    click.echo(f"Specialization threshold: {threshold}x")
    click.echo("-" * 60)

    results = analyze_specialization(trace_files, labels, threshold=threshold)

    # Display top specialists
    click.echo(f"\nTop {top} Most Specialized Experts:")
    click.echo("-" * 60)
    click.echo(f"{'Expert ID':<12} {'Category':<15} {'Score':<10} {'Interpretation'}")
    click.echo("-" * 60)

    for spec in results["top_specialists"][:top]:
        expert_id = spec["expert_id"]
        category = spec["max_category"]
        score = spec["max_score"]

        if score >= 2.0:
            interp = "STRONG (2x+)"
        elif score >= threshold:
            interp = "MODERATE"
        elif score > 1.0:
            interp = "WEAK"
        else:
            interp = "NONE"

        click.echo(f"{expert_id:<12} {category:<15} {score:.3f}      {interp}")

    # Show specialists per category
    click.echo(f"\nSpecialists per Category (threshold >= {threshold}):")
    click.echo("-" * 60)

    for cat in sorted(results["categories"]):
        specialists = results["specialists_per_category"][cat]
        click.echo(f"\n{cat}: {len(specialists)} specialists")
        if specialists:
            for s in specialists[:5]:  # Top 5
                click.echo(f"  Expert {s['expert_id']}: {s['score']:.3f}x")
            if len(specialists) > 5:
                click.echo(f"  ... and {len(specialists) - 5} more")

    # Interpretation
    click.echo("\n" + "=" * 60)
    click.echo("INTERPRETATION GUIDE")
    click.echo("=" * 60)
    click.echo("Score 1.0  → No specialization (baseline occurrence)")
    click.echo(f"Score {threshold:.1f}  → Moderate specialization (threshold)")
    click.echo("Score 2.0+ → Strong specialization (2x over-representation)")
    click.echo("\n⚠️  CAUTION: Correlation ≠ Causation")
    click.echo("   High scores suggest over-representation but do NOT prove")
    click.echo("   that an expert 'handles' a category. Could be due to:")
    click.echo("   - Load balancing auxiliary loss")
    click.echo("   - Token frequency effects")
    click.echo("   - Initialization artifacts")
    click.echo("   - Training noise")


@main.command()
@click.argument("trace_file", type=click.Path(exists=True))
def split_signatures(trace_file: str):
    """Compare signatures: prompt-only vs generated-only vs combined."""
    from .core.routing_metrics import compute_split_signatures
    from pathlib import Path

    path = Path(trace_file)
    click.echo(f"Computing split signatures for {path.name}...")
    click.echo("-" * 60)

    sigs = compute_split_signatures(path)

    click.echo("\nSignature Comparison:")
    click.echo(f"{'View':<20} {'Dimensions':<15} {'L2 Norm':<12} {'Non-zero'}")
    click.echo("-" * 60)

    for name, sig in sigs.items():
        if sig is not None:
            nonzero = np.count_nonzero(sig.vector)
            click.echo(
                f"{name:<20} {sig.vector.shape[0]:<15} {np.linalg.norm(sig.vector):.4f}      {nonzero}"
            )

    # Pairwise similarities
    click.echo("\nPairwise Cosine Similarities:")
    click.echo("-" * 60)

    pairs = [
        ("prompt", "generated"),
        ("prompt", "combined"),
        ("generated", "combined"),
    ]

    for a_name, b_name in pairs:
        if sigs[a_name] is not None and sigs[b_name] is not None:
            sim = sigs[a_name].cosine_similarity(sigs[b_name])
            click.echo(f"{a_name} vs {b_name:<12}: {sim:.4f}")

    click.echo("\nInterpretation:")
    click.echo("  - prompt vs generated < 0.9: routing differs between input and output")
    click.echo("  - prompt vs combined ≈ 1.0: prompt tokens dominate signature")
    click.echo("  - generated vs combined ≈ 1.0: generated tokens dominate signature")


@main.command()
@click.argument("trace_file", type=click.Path(exists=True))
def token_types(trace_file: str):
    """Analyze signatures stratified by token type."""
    from .core.routing_metrics import compute_token_type_signatures
    from pathlib import Path

    path = Path(trace_file)
    click.echo(f"Computing token-type stratified signatures for {path.name}...")
    click.echo("-" * 60)

    sigs = compute_token_type_signatures(path)

    click.echo("\nToken Type Signatures:")
    click.echo(f"{'Token Type':<20} {'Dimensions':<15} {'L2 Norm':<12} {'Non-zero':<10} {'Status'}")
    click.echo("-" * 70)

    for name, sig in sigs.items():
        if sig is not None:
            nonzero = np.count_nonzero(sig.vector)
            status = "✓ OK"
        else:
            nonzero = 0
            status = "✗ No tokens"

        if sig is not None:
            click.echo(
                f"{name:<20} {sig.vector.shape[0]:<15} {np.linalg.norm(sig.vector):.4f}      {nonzero:<10} {status}"
            )
        else:
            click.echo(f"{name:<20} {'N/A':<15} {'N/A':<12}      {nonzero:<10} {status}")

    # Pairwise similarities
    valid_sigs = {k: v for k, v in sigs.items() if v is not None}

    if len(valid_sigs) >= 2:
        click.echo("\nPairwise Cosine Similarities (token types):")
        click.echo("-" * 60)

        names = list(valid_sigs.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a_name, b_name = names[i], names[j]
                sim = valid_sigs[a_name].cosine_similarity(valid_sigs[b_name])
                click.echo(f"{a_name:<15} vs {b_name:<15}: {sim:.4f}")

    click.echo("\nInterpretation:")
    click.echo("  Low similarity between token types suggests routing is driven by")
    click.echo("  syntactic/token features rather than semantic category.")
    click.echo("  This helps distinguish 'experts = skills' from 'experts = token types'.")


@main.command()
@click.argument("traces_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--out", default="reports", help="Output directory for reports")
def analyze(traces_dir: str, out: str):
    """Analyze routing signatures from a suite of traces."""
    from .analysis.suite_analysis import analyze_traces
    from pathlib import Path

    traces_path = Path(traces_dir)
    output_path = Path(out)

    analyze_traces(traces_path, output_path)


@main.command()
@click.argument("trace", type=click.Path(exists=True))
@click.option(
    "--format",
    "-f",
    default="text",
    type=click.Choice(["text", "json", "prometheus"]),
    help="Output format",
)
@click.option("--output", "-o", type=click.Path(), help="Output file path")
@click.option("--collapse-k", default=8, help="Top-k experts for collapse detection")
@click.option("--collapse-warning", default=0.5, help="Warning threshold for collapse ratio")
@click.option("--collapse-critical", default=0.8, help="Critical threshold for collapse ratio")
def health(
    trace: str,
    format: str,
    output: str,
    collapse_k: int,
    collapse_warning: float,
    collapse_critical: float,
):
    """Generate routing health report for a trace.

    TRACE: Path to trace JSONL file
    """
    from .production.health_monitor import generate_health_report
    from .production.export import export_to_file, export_prometheus_metrics
    from pathlib import Path

    trace_path = Path(trace)
    report = generate_health_report(
        trace_path,
        collapse_top_k=collapse_k,
        collapse_warning=collapse_warning,
        collapse_critical=collapse_critical,
    )

    if output:
        export_to_file(report, format, Path(output))
        click.echo(f"Report saved to {output}")
    elif format == "json":
        click.echo(json.dumps(report.to_dict(), indent=2))
    elif format == "prometheus":
        click.echo(export_prometheus_metrics(report))
    else:
        click.echo(report.summary())


@main.command()
@click.argument("traces_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--output", "-o", default="batch_health_summary.json", help="Output file path")
@click.option("--collapse-k", default=8, help="Top-k experts for collapse detection")
def batch_health(traces_dir: str, output: str, collapse_k: int):
    """Generate batch health summary for all traces in a directory.

    TRACES_DIR: Path to directory containing trace JSONL files
    """
    from .production.batch_monitor import batch_health_summary
    from pathlib import Path

    traces_path = Path(traces_dir)
    trace_files = sorted(traces_path.glob("*.jsonl"))

    if not trace_files:
        click.echo(f"No trace files found in {traces_dir}", err=True)
        raise SystemExit(1)

    click.echo(f"Processing {len(trace_files)} trace files...")

    summary = batch_health_summary(
        trace_files,
        output_path=Path(output),
        collapse_top_k=collapse_k,
    )

    click.echo(f"\nBatch Health Summary")
    click.echo("=" * 50)
    click.echo(f"Traces processed: {summary.num_traces}")
    click.echo(f"Traces with collapse: {summary.traces_with_collapse}")
    click.echo(f"Traces with dead experts: {summary.traces_with_dead_experts}")
    click.echo(f"Mean Gini coefficient: {summary.mean_gini:.3f} ± {summary.std_gini:.3f}")
    click.echo(f"Mean entropy: {summary.mean_entropy:.3f} ± {summary.std_entropy:.3f}")
    click.echo(f"Mean stability: {summary.mean_stability:.3f} ± {summary.std_stability:.3f}")
    click.echo(
        f"Total alerts: {summary.total_alerts} ({summary.critical_alerts} critical, {summary.warning_alerts} warning)"
    )
    click.echo(f"\nDetailed report saved to {output}")


@main.command()
@click.argument("traces_dir", type=click.Path(exists=True))
@click.option("--output", default="baseline_validation.json", help="Output JSON file")
def validate_baselines(traces_dir: str, output: str):
    """Validate that within-category similarity > LB baseline > across-category.

    This is the critical sanity check for task-conditioned routing:
    - Within-category similarity should be ABOVE load-balancing baseline
    - Across-category similarity should be AT or BELOW load-balancing baseline

    If both are above LB baseline, the LB model doesn't fully capture routing constraints.
    """
    from collections import defaultdict

    def load_counts_and_meta(path):
        counts = None
        meta = None
        num_tokens = 0
        with open(path) as f:
            for line in f:
                obj = json.loads(line)
                if obj["type"] == "meta":
                    meta = obj["meta"]
                    num_experts = obj["meta"]["num_experts"]
                    num_layers = obj["meta"]["num_layers"]
                    counts = np.zeros((num_layers, num_experts), dtype=int)
                else:
                    num_tokens += 1
                    step = obj["step"]
                    for li, experts in enumerate(step["topk_experts"]):
                        for e in experts:
                            counts[li, e] += 1
        return counts, meta, num_tokens

    def compute_similarity(a, b):
        a_norm = a / (a.sum(axis=1, keepdims=True) + 1e-9)
        b_norm = b / (b.sum(axis=1, keepdims=True) + 1e-9)
        sims = []
        for li in range(a.shape[0]):
            sim = np.dot(a_norm[li], b_norm[li]) / (
                np.linalg.norm(a_norm[li]) * np.linalg.norm(b_norm[li]) + 1e-9
            )
            sims.append(sim)
        return np.mean(sims)

    def compute_lb_baseline(meta_a, meta_b, n_sim=200):
        num_layers = meta_a["num_layers"]
        num_experts = meta_a["num_experts"]
        top_k = meta_a.get("top_k", 8)
        tokens_a = meta_a.get("prompt_tokens", 16) + meta_a.get("generated_tokens", 32)
        tokens_b = meta_b.get("prompt_tokens", 16) + meta_b.get("generated_tokens", 32)

        sims = []
        for _ in range(n_sim):
            sim_a = np.zeros((num_layers, num_experts))
            sim_b = np.zeros((num_layers, num_experts))
            events_a = (tokens_a * top_k) // num_layers
            events_b = (tokens_b * top_k) // num_layers
            for li in range(num_layers):
                for _ in range(events_a):
                    experts = np.random.choice(num_experts, size=top_k, replace=False)
                    sim_a[li, experts] += 1
                for _ in range(events_b):
                    experts = np.random.choice(num_experts, size=top_k, replace=False)
                    sim_b[li, experts] += 1
            sims.append(compute_similarity(sim_a, sim_b))
        return np.mean(sims), np.std(sims), np.percentile(sims, 2.5), np.percentile(sims, 97.5)

    traces_path = Path(traces_dir)
    trace_files = sorted(traces_path.glob("*.jsonl"))

    if not trace_files:
        click.echo(f"No trace files found in {traces_dir}", err=True)
        raise SystemExit(1)

    click.echo(f"Loading {len(trace_files)} traces...")

    traces_by_category = defaultdict(list)
    all_traces = []

    for tf in trace_files:
        counts, meta, num_tokens = load_counts_and_meta(tf)
        if counts is None:
            continue
        name = tf.stem
        parts = name.split("__")
        category = parts[0] if len(parts) > 0 else "unknown"
        traces_by_category[category].append(
            {"name": name, "counts": counts, "meta": meta, "tokens": num_tokens}
        )
        all_traces.append(
            {
                "name": name,
                "category": category,
                "counts": counts,
                "meta": meta,
                "tokens": num_tokens,
            }
        )

    categories = sorted(traces_by_category.keys())
    click.echo(f"Found {len(categories)} categories: {', '.join(categories)}")

    click.echo("\nComputing within-category similarities...")
    within_sims = []
    for cat in categories:
        cat_traces = traces_by_category[cat]
        for i in range(len(cat_traces)):
            for j in range(i + 1, len(cat_traces)):
                sim = compute_similarity(cat_traces[i]["counts"], cat_traces[j]["counts"])
                within_sims.append(sim)

    click.echo("Computing across-category similarities...")
    across_sims = []
    for i, cat_i in enumerate(categories):
        for cat_j in categories[i + 1 :]:
            for ti in traces_by_category[cat_i]:
                for tj in traces_by_category[cat_j]:
                    sim = compute_similarity(ti["counts"], tj["counts"])
                    across_sims.append(sim)

    click.echo("Computing load-balancing baseline (200 simulations per pair)...")
    lb_sims = []
    sample_pairs = []
    for cat in categories[:2]:
        cat_traces = traces_by_category[cat]
        if len(cat_traces) >= 2:
            sample_pairs.append((cat_traces[0], cat_traces[1]))
    if len(categories) >= 2:
        sample_pairs.append(
            (traces_by_category[categories[0]][0], traces_by_category[categories[1]][0])
        )

    for t1, t2 in sample_pairs:
        lb_mean, lb_std, lb_low, lb_high = compute_lb_baseline(t1["meta"], t2["meta"], n_sim=200)
        lb_sims.append(lb_mean)

    within_mean = np.mean(within_sims) if within_sims else 0
    within_std = np.std(within_sims) if within_sims else 0
    across_mean = np.mean(across_sims) if across_sims else 0
    across_std = np.std(across_sims) if across_sims else 0
    lb_mean = np.mean(lb_sims) if lb_sims else 0
    lb_std = np.std(lb_sims) if lb_sims else 0

    click.echo("\n" + "=" * 60)
    click.echo("BASELINE VALIDATION RESULTS")
    click.echo("=" * 60)

    click.echo(
        f"\nWithin-category similarity:  {within_mean:.4f} ± {within_std:.4f} (n={len(within_sims)})"
    )
    click.echo(
        f"Across-category similarity:  {across_mean:.4f} ± {across_std:.4f} (n={len(across_sims)})"
    )
    click.echo(f"Load-balancing baseline:     {lb_mean:.4f} ± {lb_std:.4f}")

    click.echo("\n" + "-" * 60)
    click.echo("VALIDATION CHECKS")
    click.echo("-" * 60)

    within_above_lb = within_mean > lb_mean
    across_below_lb = across_mean < lb_mean
    separation = within_mean - across_mean

    click.echo(f"\n1. Within-category > LB baseline? {'✓ YES' if within_above_lb else '✗ NO'}")
    click.echo(f"   {within_mean:.4f} {'>' if within_above_lb else '≤'} {lb_mean:.4f}")
    if not within_above_lb:
        click.echo("   WARNING: Within-category similarity should be above LB baseline!")

    click.echo(f"\n2. Across-category < LB baseline? {'✓ YES' if across_below_lb else '✗ NO'}")
    click.echo(f"   {across_mean:.4f} {'<' if across_below_lb else '≥'} {lb_mean:.4f}")
    if not across_below_lb:
        click.echo("   NOTE: If both above LB, model may not fully capture routing constraints.")

    click.echo(f"\n3. Within vs Across separation: {separation:.4f}")
    if separation > 0.1:
        click.echo("   ✓ STRONG separation (task-conditioned routing confirmed)")
    elif separation > 0.05:
        click.echo("   ~ MODERATE separation")
    else:
        click.echo("   ✗ WEAK separation (routing may not be task-conditioned)")

    within_z = (within_mean - lb_mean) / (lb_std + 1e-9)
    across_z = (across_mean - lb_mean) / (lb_std + 1e-9)

    click.echo(f"\n4. Z-scores from LB baseline:")
    click.echo(f"   Within-category:  {within_z:+.2f}σ")
    click.echo(f"   Across-category:  {across_z:+.2f}σ")

    clean_separation = within_above_lb and across_below_lb and separation > 0.1

    click.echo("\n" + "=" * 60)
    if clean_separation:
        click.echo("✓ CLEAN SEPARATION ACHIEVED")
        click.echo("  Within-category > LB baseline > Across-category")
        click.echo("  This confirms task-conditioned routing behavior.")
    else:
        click.echo("⚠ SEPARATION NOT CLEAN")
        click.echo("  Check if LB model fully captures routing constraints.")
    click.echo("=" * 60)

    result = {
        "within_category": {
            "mean": float(within_mean),
            "std": float(within_std),
            "n": len(within_sims),
        },
        "across_category": {
            "mean": float(across_mean),
            "std": float(across_std),
            "n": len(across_sims),
        },
        "lb_baseline": {"mean": float(lb_mean), "std": float(lb_std)},
        "validation": {
            "within_above_lb": bool(within_above_lb),
            "across_below_lb": bool(across_below_lb),
            "separation": float(separation),
            "clean_separation": bool(clean_separation),
        },
    }

    with open(output, "w") as f:
        json.dump(result, f, indent=2)
    click.echo(f"\nResults saved to {output}")


@main.command()
@click.argument("traces_dir", type=click.Path(exists=True))
@click.option("--output", default="classifier_results.json", help="Output JSON file")
@click.option("--cv-folds", default=5, help="Cross-validation folds")
def classify(traces_dir: str, output: str, cv_folds: int):
    """Train linear classifier to predict task category from routing signatures.

    This proves that routing signatures contain linearly separable task information.
    If accuracy >> random baseline, routing is task-conditioned.

    Example:
        moexray classify traces_80/ --cv-folds 5
    """
    from collections import defaultdict
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    def load_signature(path):
        counts = None
        with open(path) as f:
            for line in f:
                obj = json.loads(line)
                if obj["type"] == "meta":
                    num_experts = obj["meta"]["num_experts"]
                    num_layers = obj["meta"]["num_layers"]
                    counts = np.zeros((num_layers, num_experts), dtype=float)
                else:
                    step = obj["step"]
                    for li, experts in enumerate(step["topk_experts"]):
                        for e in experts:
                            counts[li, e] += 1
        if counts is None:
            return None
        counts = counts / (counts.sum(axis=1, keepdims=True) + 1e-9)
        return counts.flatten()

    traces_path = Path(traces_dir)
    trace_files = sorted(traces_path.glob("*.jsonl"))

    if not trace_files:
        click.echo(f"No trace files found in {traces_dir}", err=True)
        raise SystemExit(1)

    click.echo(f"Loading {len(trace_files)} traces...")

    X = []
    y = []
    names = []

    for tf in trace_files:
        sig = load_signature(tf)
        if sig is None:
            continue
        name = tf.stem
        parts = name.split("__")
        category = parts[0] if len(parts) > 0 else "unknown"
        X.append(sig)
        y.append(category)
        names.append(name)

    X = np.array(X)
    y = np.array(y)

    categories = sorted(set(y))
    n_classes = len(categories)
    n_samples = len(X)
    n_features = X.shape[1]

    click.echo(f"Samples: {n_samples}")
    click.echo(f"Features: {n_features} (layers × experts)")
    click.echo(f"Categories: {n_classes} ({', '.join(categories)})")
    click.echo(f"Category distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    random_baseline = 1.0 / n_classes
    click.echo(f"\nRandom baseline accuracy: {random_baseline:.4f}")

    click.echo(f"\nTraining Logistic Regression with {cv_folds}-fold cross-validation...")

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")

    click.echo("\n" + "=" * 60)
    click.echo("CLASSIFICATION RESULTS")
    click.echo("=" * 60)

    mean_acc = scores.mean()
    std_acc = scores.std()

    click.echo(f"\nCross-validated accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    click.echo(f"Per-fold accuracies: {[f'{s:.4f}' for s in scores]}")

    improvement = (mean_acc - random_baseline) / random_baseline * 100
    click.echo(f"\nImprovement over random: {improvement:.1f}%")
    click.echo(f"Random baseline: {random_baseline:.4f}")
    click.echo(f"Our accuracy:     {mean_acc:.4f}")

    if mean_acc > 0.9:
        strength = "EXCELLENT"
    elif mean_acc > 0.8:
        strength = "STRONG"
    elif mean_acc > 0.7:
        strength = "GOOD"
    elif mean_acc > random_baseline * 2:
        strength = "MODERATE"
    else:
        strength = "WEAK"

    click.echo(f"\n→ {strength}: Routing signatures contain linearly separable task information")

    if mean_acc > random_baseline * 1.5:
        click.echo("  This confirms task-conditioned routing behavior.")

    click.echo("\n" + "-" * 60)
    click.echo("PER-CLASS ANALYSIS")
    click.echo("-" * 60)

    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import classification_report, confusion_matrix

    y_pred = cross_val_predict(clf, X, y, cv=cv)

    click.echo("\nClassification Report:")
    click.echo(classification_report(y, y_pred, target_names=categories))

    click.echo("Confusion Matrix:")
    cm = confusion_matrix(y, y_pred, labels=categories)
    header = "True\\Pred  " + "  ".join(f"{c[:6]:>6}" for c in categories)
    click.echo(header)
    for i, cat in enumerate(categories):
        row = " ".join(f"{cm[i, j]:>6}" for j in range(len(categories)))
        click.echo(f"{cat[:6]:>6}  {row}")

    result = {
        "accuracy": {
            "mean": float(mean_acc),
            "std": float(std_acc),
            "per_fold": [float(s) for s in scores],
        },
        "random_baseline": float(random_baseline),
        "improvement_percent": float(improvement),
        "n_samples": n_samples,
        "n_features": n_features,
        "n_classes": n_classes,
        "categories": categories,
        "confusion_matrix": cm.tolist(),
    }

    with open(output, "w") as f:
        json.dump(result, f, indent=2)
    click.echo(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
