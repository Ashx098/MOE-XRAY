"""Quickstart trace script: capture MoE routing from OLMoE."""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


@dataclass
class TraceMeta:
    model_id: str
    revision: Optional[str]
    dtype: str
    quant: Optional[str]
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
    topk_experts: List[List[int]]
    topk_probs: List[List[float]]


def main():
    model_id = "models/OLMoE-1B-7B-0125-Instruct"
    prompt = "Explain MoE routing like I'm an ML engineer. Keep it tight."
    out_path = Path("trace.jsonl")

    max_new_tokens = 32
    temperature = 0.0
    topk = 8

    device = "cuda" if torch.cuda.is_available() else "cpu"

    qconf = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype="auto",
        attn_implementation="sdpa",
        quantization_config=qconf,
    )
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    attn_mask = inputs.get("attention_mask", None)
    if attn_mask is not None:
        attn_mask = attn_mask.to(model.device)

    prompt_token_count = input_ids.shape[1]

    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            output_router_logits=True,
            return_dict=True,
            use_cache=True,
        )

    router_logits_layers = out.router_logits
    num_layers = len(router_logits_layers)
    num_experts = router_logits_layers[0].shape[-1] if router_logits_layers else 64

    meta = TraceMeta(
        model_id=model_id,
        revision=None,
        dtype=str(next(model.parameters()).dtype),
        quant="bnb4-nf4",
        device=device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k_experts=topk,
        prompt=prompt,
        num_layers=num_layers,
        num_experts=num_experts,
        prompt_tokens=prompt_token_count,
    )

    B, T = input_ids.shape
    assert B == 1, "MVP expects batch size 1"

    toks = [tokenizer.decode([tid]) for tid in input_ids[0].tolist()]

    with out_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "meta", "meta": asdict(meta)}) + "\n")

        for t in range(T):
            topk_experts_by_layer = []
            topk_probs_by_layer = []
            for layer_logits in router_logits_layers:
                if layer_logits.dim() == 2:
                    logits_t = layer_logits[t, :]
                else:
                    logits_t = layer_logits[0, t, :]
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

        for i in range(max_new_tokens):
            with torch.no_grad():
                out_i = model(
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
            token_position = prompt_token_count + i

            topk_experts_by_layer = []
            topk_probs_by_layer = []
            for layer_logits in out_i.router_logits:
                if layer_logits.dim() == 2:
                    logits_t = layer_logits[-1, :]
                else:
                    logits_t = layer_logits[0, -1, :]
                probs_t = F.softmax(logits_t, dim=-1)
                vals, idx = torch.topk(probs_t, k=min(topk, probs_t.numel()))
                topk_experts_by_layer.append(idx.cpu().tolist())
                topk_probs_by_layer.append(vals.cpu().tolist())

            step = RoutingStep(
                step_type="gen",
                step_index=i,
                token_position=token_position,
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

    print(f"Wrote trace to: {out_path.resolve()}")
    print(f"  Prompt tokens: {prompt_token_count}")
    print(f"  Generated tokens: {max_new_tokens}")
    print(f"  Layers: {num_layers}, Experts: {num_experts}")


if __name__ == "__main__":
    main()
