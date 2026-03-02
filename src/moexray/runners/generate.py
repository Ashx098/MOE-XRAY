"""Runner: generate traces from prompts."""

from pathlib import Path

from ..core.tracer import JSONLTraceWriter
from ..core.types import TraceMeta


def generate_trace(
    model_name: str,
    prompt: str,
    output_path: Path,
    adapter: str = "olmoe",
    device: str = "cuda",
    dtype: str = "float16",
    seed: int = 42,
    max_new_tokens: int = 100,
    **gen_params,
) -> TraceMeta:
    """Run inference and capture routing trace."""
    ...
