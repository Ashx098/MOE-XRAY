"""Core types for MoE routing traces."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class RoutingEvent:
    layer_idx: int
    token_idx: int
    token_str: str
    token_id: int
    topk_expert_ids: list[int]
    topk_probs: list[float]
    timestamp: Optional[float] = None
    router_logits: Optional[list[float]] = None


@dataclass
class TraceMeta:
    model_name: str
    model_revision: str
    device: str
    dtype: str
    quant: Optional[str]
    top_k: int
    prompt: str
    tokenizer_hash: str
    seed: int
    generation_params: dict = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    trace_version: str = "1.0"


@dataclass
class SuiteManifest:
    model_name: str
    adapter: str
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    traces: list[dict] = field(default_factory=list)
    aggregated_metrics: dict = field(default_factory=dict)
