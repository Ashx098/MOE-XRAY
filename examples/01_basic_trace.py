#!/usr/bin/env python3
"""
Example 1: Basic Trace Generation

This example shows how to generate a routing trace for a single prompt.
"""

from moexray.adapters.olmoe import OLMoEAdapter
from moexray.core.io import write_trace, TraceMeta, RoutingStep
import json


def main():
    # Initialize the adapter
    print("Loading OLMoE model...")
    adapter = OLMoEAdapter(
        model_name="models/OLMoE-1B-7B-0125-Instruct",
        device="cuda",
        load_in_4bit=True,
    )

    # Generate a trace
    prompt = "Write a Python function to check if a string is a palindrome."
    print(f"Prompt: {prompt}")

    # Install hooks to capture routing
    adapter.install_hooks()

    # Generate (this captures routing events)
    events = adapter.generate(prompt, max_new_tokens=64, temperature=0.0)

    # Remove hooks
    adapter.remove_hooks()

    # Save trace
    output_path = "example_trace.jsonl"

    # Build metadata
    meta = TraceMeta(
        model_id="OLMoE-1B-7B-0125-Instruct",
        revision="main",
        dtype="float16",
        quant="4bit",
        device="cuda",
        max_new_tokens=64,
        temperature=0.0,
        top_k_experts=8,
        prompt=prompt,
        num_layers=adapter.num_layers,
        num_experts=adapter.num_experts,
        prompt_tokens=len(
            [e for e in events if hasattr(e, "step_type") and e.step_type == "prompt"]
        ),
    )

    # Convert events to steps
    steps = []
    for event in events:
        step = RoutingStep(
            step_type=event.step_type if hasattr(event, "step_type") else "gen",
            step_index=event.token_idx if hasattr(event, "token_idx") else 0,
            token_position=event.token_idx if hasattr(event, "token_idx") else 0,
            token_id=event.token_id if hasattr(event, "token_id") else 0,
            token_str=event.token_str if hasattr(event, "token_str") else "",
            topk_experts=event.topk_expert_ids if hasattr(event, "topk_expert_ids") else [],
            topk_probs=event.topk_probs if hasattr(event, "topk_probs") else [],
        )
        steps.append(step)

    write_trace(output_path, meta, steps)
    print(f"Trace saved to {output_path}")
    print(f"Total tokens: {len(steps)}")

    # Print some routing stats
    print("\nRouting Statistics:")
    print(f"  Layers: {adapter.num_layers}")
    print(f"  Experts per layer: {adapter.num_experts}")
    print(f"  Top-k experts selected: {adapter.top_k}")


if __name__ == "__main__":
    main()
