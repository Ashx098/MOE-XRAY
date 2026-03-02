"""Export health metrics in various formats."""

from typing import Dict
from pathlib import Path
import json

from moexray.production.health_monitor import HealthReport


def export_prometheus_metrics(report: HealthReport, prefix: str = "moe_routing") -> str:
    """
    Export metrics in Prometheus text format.

    Args:
        report: HealthReport to export
        prefix: Metric name prefix

    Returns:
        Prometheus-formatted text
    """
    lines = []

    # Help and type declarations
    metrics = [
        (f"{prefix}_collapse_detected", "gauge", "Whether routing collapse is detected (0/1)"),
        (f"{prefix}_collapse_ratio", "gauge", "Ratio of tokens handled by top-k experts"),
        (f"{prefix}_gini_coefficient", "gauge", "Gini coefficient of expert load balance"),
        (f"{prefix}_entropy_mean", "gauge", "Mean routing entropy across layers"),
        (f"{prefix}_entropy_max", "gauge", "Theoretical maximum entropy"),
        (f"{prefix}_stability_hard_mean", "gauge", "Mean hard routing stability"),
        (f"{prefix}_stability_soft_mean", "gauge", "Mean soft routing stability"),
        (f"{prefix}_total_tokens", "gauge", "Total number of tokens"),
        (f"{prefix}_dead_experts", "gauge", "Number of experts with zero activations"),
        (f"{prefix}_underutilized_experts", "gauge", "Number of underutilized experts"),
        (f"{prefix}_overutilized_experts", "gauge", "Number of overutilized experts"),
        (f"{prefix}_alerts_total", "gauge", "Total number of alerts"),
        (f"{prefix}_alerts_critical", "gauge", "Number of critical alerts"),
        (f"{prefix}_alerts_warning", "gauge", "Number of warning alerts"),
    ]

    for name, mtype, help_text in metrics:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {mtype}")

    # Metric values with labels
    labels = f'trace_id="{report.trace_id}",model="{report.model_name}"'

    lines.append(f"{prefix}_collapse_detected{{{labels}}} {1 if report.collapse_detected else 0}")
    lines.append(f"{prefix}_collapse_ratio{{{labels}}} {report.collapse_ratio:.6f}")
    lines.append(f"{prefix}_gini_coefficient{{{labels}}} {report.gini_coefficient:.6f}")
    lines.append(f"{prefix}_entropy_mean{{{labels}}} {report.mean_entropy:.6f}")
    lines.append(f"{prefix}_entropy_max{{{labels}}} {report.max_entropy:.6f}")
    lines.append(f"{prefix}_stability_hard_mean{{{labels}}} {report.mean_hard_stability:.6f}")
    lines.append(f"{prefix}_stability_soft_mean{{{labels}}} {report.mean_soft_stability:.6f}")
    lines.append(f"{prefix}_total_tokens{{{labels}}} {report.total_tokens}")
    lines.append(f"{prefix}_dead_experts{{{labels}}} {len(report.dead_experts_list)}")
    lines.append(f"{prefix}_underutilized_experts{{{labels}}} {len(report.underutilized_experts)}")
    lines.append(f"{prefix}_overutilized_experts{{{labels}}} {len(report.overutilized_experts)}")
    lines.append(f"{prefix}_alerts_total{{{labels}}} {len(report.alerts)}")
    lines.append(
        f"{prefix}_alerts_critical{{{labels}}} {sum(1 for a in report.alerts if a.level == 'critical')}"
    )
    lines.append(
        f"{prefix}_alerts_warning{{{labels}}} {sum(1 for a in report.alerts if a.level == 'warning')}"
    )

    # Per-layer entropy
    lines.append(f"# HELP {prefix}_entropy_per_layer Entropy per layer")
    lines.append(f"# TYPE {prefix}_entropy_per_layer gauge")
    for i, ent in enumerate(report.entropy_per_layer):
        lines.append(f'{prefix}_entropy_per_layer{{{labels},layer="{i}"}} {ent:.6f}')

    return "\n".join(lines)


def export_json_metrics(report: HealthReport) -> Dict:
    """
    Export metrics as JSON for API consumption.

    Returns:
        Dictionary with all metrics
    """
    return report.to_dict()


def export_to_file(
    report: HealthReport,
    format: str,
    path: Path,
    prefix: str = "moe_routing",
) -> None:
    """
    Export report to file in specified format.

    Args:
        report: HealthReport to export
        format: One of "json", "prometheus", "text"
        path: Output file path
        prefix: Metric prefix for Prometheus format
    """
    if format == "json":
        with open(path, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
    elif format == "prometheus":
        content = export_prometheus_metrics(report, prefix=prefix)
        with open(path, "w") as f:
            f.write(content)
    elif format == "text":
        with open(path, "w") as f:
            f.write(report.summary())
    else:
        raise ValueError(f"Unknown format: {format}")
