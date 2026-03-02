"""Core I/O: trace reading and writing."""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator, Optional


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
    topk_experts: list
    topk_probs: list


def read_trace(path: Path) -> tuple[TraceMeta, list[RoutingStep]]:
    """Read a trace file and return meta + steps."""
    meta = None
    steps = []
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            if obj["type"] == "meta":
                meta = TraceMeta(**obj["meta"])
            else:
                steps.append(RoutingStep(**obj["step"]))
    return meta, steps


def write_trace(path: Path, meta: TraceMeta, steps: Iterator[RoutingStep]) -> None:
    """Write a trace file."""
    with open(path, "w") as f:
        f.write(json.dumps({"type": "meta", "meta": asdict(meta)}) + "\n")
        for step in steps:
            f.write(json.dumps({"type": "step", "step": asdict(step)}) + "\n")
