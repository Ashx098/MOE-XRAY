"""Batch health monitoring across multiple traces."""

from dataclasses import dataclass
from typing import List, Dict, Optional
from pathlib import Path
import numpy as np
import json

from moexray.production.health_monitor import generate_health_report, HealthReport


@dataclass
class BatchSummary:
    """Summary statistics across multiple traces."""

    num_traces: int
    traces_with_collapse: int
    traces_with_dead_experts: int
    mean_gini: float
    std_gini: float
    mean_entropy: float
    std_entropy: float
    mean_stability: float
    std_stability: float
    total_alerts: int
    critical_alerts: int
    warning_alerts: int
    per_trace_summaries: List[Dict]


def batch_health_summary(
    trace_paths: List[Path],
    output_path: Optional[Path] = None,
    **health_kwargs,
) -> BatchSummary:
    """
    Generate health summary across multiple traces.

    Args:
        trace_paths: List of trace file paths
        output_path: Optional path to save JSON summary
        **health_kwargs: Arguments passed to generate_health_report

    Returns:
        BatchSummary with aggregated statistics
    """
    reports: List[HealthReport] = []
    for path in trace_paths:
        try:
            report = generate_health_report(path, **health_kwargs)
            reports.append(report)
        except Exception as e:
            print(f"Warning: Failed to process {path}: {e}")

    if not reports:
        return BatchSummary(
            num_traces=0,
            traces_with_collapse=0,
            traces_with_dead_experts=0,
            mean_gini=0.0,
            std_gini=0.0,
            mean_entropy=0.0,
            std_entropy=0.0,
            mean_stability=0.0,
            std_stability=0.0,
            total_alerts=0,
            critical_alerts=0,
            warning_alerts=0,
            per_trace_summaries=[],
        )

    # Aggregate statistics
    ginis = [r.gini_coefficient for r in reports]
    entropies = [r.mean_entropy for r in reports]
    stabilities = [r.mean_hard_stability for r in reports]

    traces_with_collapse = sum(1 for r in reports if r.collapse_detected)
    traces_with_dead = sum(1 for r in reports if len(r.dead_experts_list) > 0)

    total_alerts = sum(len(r.alerts) for r in reports)
    critical_alerts = sum(1 for r in reports for a in r.alerts if a.level == "critical")
    warning_alerts = sum(1 for r in reports for a in r.alerts if a.level == "warning")

    per_trace = [r.to_dict() for r in reports]

    summary = BatchSummary(
        num_traces=len(reports),
        traces_with_collapse=traces_with_collapse,
        traces_with_dead_experts=traces_with_dead,
        mean_gini=float(np.mean(ginis)),
        std_gini=float(np.std(ginis)),
        mean_entropy=float(np.mean(entropies)),
        std_entropy=float(np.std(entropies)),
        mean_stability=float(np.mean(stabilities)),
        std_stability=float(np.std(stabilities)),
        total_alerts=total_alerts,
        critical_alerts=critical_alerts,
        warning_alerts=warning_alerts,
        per_trace_summaries=per_trace,
    )

    if output_path:
        with open(output_path, "w") as f:
            json.dump(
                {
                    "summary": {
                        "num_traces": summary.num_traces,
                        "traces_with_collapse": summary.traces_with_collapse,
                        "traces_with_dead_experts": summary.traces_with_dead_experts,
                        "mean_gini": summary.mean_gini,
                        "std_gini": summary.std_gini,
                        "mean_entropy": summary.mean_entropy,
                        "std_entropy": summary.std_entropy,
                        "mean_stability": summary.mean_stability,
                        "std_stability": summary.std_stability,
                        "total_alerts": summary.total_alerts,
                        "critical_alerts": summary.critical_alerts,
                        "warning_alerts": summary.warning_alerts,
                    },
                    "per_trace": summary.per_trace_summaries,
                },
                f,
                indent=2,
            )

    return summary
