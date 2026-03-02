"""Suite runner: batch trace generation and reporting."""

import json
from pathlib import Path
from typing import Optional

from ..core.types import SuiteManifest, TraceMeta


def run_suite(
    prompt_dir: Path,
    output_dir: Path,
    model_name: str,
    adapter: str = "olmoe",
    include_logits: bool = False,
    **gen_params,
) -> SuiteManifest:
    """Run multiple prompts and generate summary report with manifest."""
    ...


def save_manifest(manifest: SuiteManifest, output_dir: Path) -> Path:
    """Save suite manifest to manifest.json."""
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest.__dict__, f, indent=2, default=str)
    return manifest_path


def aggregate_metrics(traces: list[TraceMeta]) -> dict:
    """Compute aggregated metrics across all traces in suite."""
    ...
