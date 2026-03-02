"""Production health monitoring for MoE routing.

Detects:
- Routing collapse (few experts handle most tokens)
- Expert underutilization
- Entropy anomalies
- Low stability tokens
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path
import json
import numpy as np
from datetime import datetime

from moexray.core.metrics import routing_entropy, load_balance_gini, dead_experts


@dataclass
class Alert:
    """Single alert from health monitoring."""

    level: str  # "info", "warning", "critical"
    category: str  # "collapse", "utilization", "entropy", "stability"
    message: str
    details: Dict = field(default_factory=dict)


@dataclass
class HealthReport:
    """Complete health report for a routing trace."""

    trace_id: str
    timestamp: str
    model_name: str

    # Collapse detection
    collapse_detected: bool
    collapse_severity: str  # "none", "warning", "critical"
    collapse_ratio: float  # % of tokens handled by top-k experts

    # Load balance
    gini_coefficient: float
    expert_utilization: Dict[int, float]  # expert_id -> %
    underutilized_experts: List[int]  # < 1% of total
    overutilized_experts: List[int]  # > 10% of total
    dead_experts_list: List[int]  # 0 activations

    # Entropy metrics
    mean_entropy: float
    max_entropy: float  # Theoretical max for num_experts
    entropy_per_layer: List[float]
    entropy_anomalies: List[Dict]  # [{layer, entropy, z_score}]

    # Stability metrics
    mean_hard_stability: float
    mean_soft_stability: float
    low_stability_tokens: List[Dict]  # [{position, token, stability}]

    # Token count
    total_tokens: int
    prompt_tokens: int
    generation_tokens: int

    # Alerts
    alerts: List[Alert]

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON export."""
        return {
            "trace_id": self.trace_id,
            "timestamp": self.timestamp,
            "model_name": self.model_name,
            "collapse": {
                "detected": self.collapse_detected,
                "severity": self.collapse_severity,
                "ratio": self.collapse_ratio,
            },
            "load_balance": {
                "gini_coefficient": self.gini_coefficient,
                "num_underutilized": len(self.underutilized_experts),
                "num_overutilized": len(self.overutilized_experts),
                "num_dead": len(self.dead_experts_list),
                "underutilized": self.underutilized_experts,
                "overutilized": self.overutilized_experts,
                "dead": self.dead_experts_list,
            },
            "entropy": {
                "mean": self.mean_entropy,
                "max_theoretical": self.max_entropy,
                "utilization_ratio": self.mean_entropy / self.max_entropy
                if self.max_entropy > 0
                else 0,
                "per_layer": self.entropy_per_layer,
                "anomalies": self.entropy_anomalies,
            },
            "stability": {
                "mean_hard": self.mean_hard_stability,
                "mean_soft": self.mean_soft_stability,
                "low_stability_count": len(self.low_stability_tokens),
            },
            "tokens": {
                "total": self.total_tokens,
                "prompt": self.prompt_tokens,
                "generation": self.generation_tokens,
            },
            "alerts": [
                {
                    "level": a.level,
                    "category": a.category,
                    "message": a.message,
                    "details": a.details,
                }
                for a in self.alerts
            ],
        }

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            f"Health Report: {self.trace_id}",
            "=" * 50,
            f"Timestamp: {self.timestamp}",
            f"Model: {self.model_name}",
            "",
            "COLLAPSE DETECTION:",
            f"  Detected: {self.collapse_detected}",
            f"  Severity: {self.collapse_severity}",
            f"  Top-k ratio: {self.collapse_ratio:.1%}",
            "",
            "LOAD BALANCE:",
            f"  Gini coefficient: {self.gini_coefficient:.3f}",
            f"  Underutilized (<1%): {len(self.underutilized_experts)} experts",
            f"  Overutilized (>10%): {len(self.overutilized_experts)} experts",
            f"  Dead (0 count): {len(self.dead_experts_list)} experts",
            "",
            "ENTROPY:",
            f"  Mean: {self.mean_entropy:.3f} / {self.max_entropy:.3f} bits",
            f"  Utilization: {self.mean_entropy / self.max_entropy * 100:.1f}%"
            if self.max_entropy > 0
            else "  Utilization: N/A",
            f"  Anomalous layers: {len(self.entropy_anomalies)}",
            "",
            "STABILITY:",
            f"  Mean hard: {self.mean_hard_stability:.3f}",
            f"  Mean soft: {self.mean_soft_stability:.3f}",
            f"  Low stability tokens: {len(self.low_stability_tokens)}",
            "",
            f"ALERTS: {len(self.alerts)}",
        ]

        for alert in self.alerts:
            lines.append(f"  [{alert.level.upper()}] {alert.category}: {alert.message}")

        return "\n".join(lines)


def detect_collapse(
    expert_counts: np.ndarray,
    top_k: int = 8,
    warning_threshold: float = 0.5,
    critical_threshold: float = 0.8,
) -> Dict:
    """
    Detect if routing has collapsed to few experts.

    Args:
        expert_counts: Total activation counts per expert (num_experts,)
        top_k: Number of top experts to check
        warning_threshold: Ratio for warning level
        critical_threshold: Ratio for critical level

    Returns:
        {detected, severity, ratio, top_experts}
    """
    total = np.sum(expert_counts)
    if total == 0:
        return {"detected": False, "severity": "none", "ratio": 0.0, "top_experts": []}

    sorted_indices = np.argsort(expert_counts)[::-1]
    top_k_actual = min(top_k, len(expert_counts))
    top_experts = sorted_indices[:top_k_actual].tolist()
    top_k_count = np.sum(expert_counts[top_experts])
    ratio = float(top_k_count / total)

    if ratio >= critical_threshold:
        severity = "critical"
        detected = True
    elif ratio >= warning_threshold:
        severity = "warning"
        detected = True
    else:
        severity = "none"
        detected = False

    return {
        "detected": detected,
        "severity": severity,
        "ratio": ratio,
        "top_experts": [int(e) for e in top_experts],
    }


def compute_expert_utilization(
    expert_counts: np.ndarray,
    underutilized_threshold: float = 0.01,
    overutilized_threshold: float = 0.10,
) -> Dict:
    """
    Compute utilization percentage for each expert.

    Returns:
        {utilization: {expert: %}, underutilized: [...], overutilized: [...]}
    """
    total = np.sum(expert_counts)
    if total == 0:
        return {
            "utilization": {i: 0.0 for i in range(len(expert_counts))},
            "underutilized": [],
            "overutilized": [],
        }

    utilization = {i: float(c / total) for i, c in enumerate(expert_counts)}
    underutilized = [i for i, u in utilization.items() if u < underutilized_threshold]
    overutilized = [i for i, u in utilization.items() if u > overutilized_threshold]

    return {
        "utilization": utilization,
        "underutilized": underutilized,
        "overutilized": overutilized,
    }


def detect_entropy_anomalies(
    entropy_per_layer: List[float],
    z_threshold: float = 2.0,
) -> List[Dict]:
    """
    Find layers with anomalous routing entropy.

    Args:
        entropy_per_layer: Entropy value for each layer
        z_threshold: Z-score threshold for anomaly

    Returns:
        List of {layer, entropy, z_score} for anomalous layers
    """
    entropies = np.array(entropy_per_layer)
    mean = np.mean(entropies)
    std = np.std(entropies)

    if std == 0:
        return []

    anomalies = []
    for i, e in enumerate(entropies):
        z = abs(e - mean) / std
        if z > z_threshold:
            anomalies.append(
                {
                    "layer": i,
                    "entropy": float(e),
                    "z_score": float(z),
                    "direction": "low" if e < mean else "high",
                }
            )

    return anomalies


def generate_health_report(
    trace_path: Path,
    collapse_top_k: int = 8,
    collapse_warning: float = 0.5,
    collapse_critical: float = 0.8,
    entropy_z_threshold: float = 2.0,
    stability_threshold: float = 0.2,
    utilization_under: float = 0.01,
    utilization_over: float = 0.10,
) -> HealthReport:
    """
    Generate complete health report for a routing trace.

    Args:
        trace_path: Path to trace JSONL file
        collapse_*: Collapse detection parameters
        entropy_z_threshold: Z-score for entropy anomaly
        stability_threshold: Threshold for low stability tokens
        utilization_*: Utilization thresholds

    Returns:
        HealthReport with all metrics and alerts
    """
    # Load trace
    steps = []
    meta = None
    with open(trace_path) as f:
        for line in f:
            obj = json.loads(line)
            if obj["type"] == "meta":
                meta = obj["meta"]
            elif obj["type"] == "step":
                steps.append(obj["step"])

    if meta is None:
        raise ValueError(f"No metadata in trace: {trace_path}")

    num_layers = meta["num_layers"]
    num_experts = meta["num_experts"]
    model_name = meta.get("model_name", "unknown")
    max_entropy = np.log2(num_experts)  # Theoretical max

    # Compute expert counts (total and per-layer)
    total_counts = np.zeros(num_experts, dtype=int)
    layer_counts = np.zeros((num_layers, num_experts), dtype=int)
    prompt_tokens = 0
    gen_tokens = 0

    for step in steps:
        if step["step_type"] == "prompt":
            prompt_tokens += 1
        else:
            gen_tokens += 1

        for layer_idx, experts in enumerate(step["topk_experts"]):
            for expert_id in experts:
                total_counts[expert_id] += 1
                layer_counts[layer_idx, expert_id] += 1

    # Collapse detection
    collapse_result = detect_collapse(
        total_counts,
        top_k=collapse_top_k,
        warning_threshold=collapse_warning,
        critical_threshold=collapse_critical,
    )

    # Load balance
    gini = load_balance_gini(total_counts)
    utilization_result = compute_expert_utilization(
        total_counts,
        underutilized_threshold=utilization_under,
        overutilized_threshold=utilization_over,
    )
    dead_list = dead_experts(total_counts, threshold=0)

    # Entropy per layer
    entropy_per_layer = []
    for layer_idx in range(num_layers):
        counts = layer_counts[layer_idx]
        total = np.sum(counts)
        if total > 0:
            probs = counts / total
            ent = routing_entropy(probs)
        else:
            ent = 0.0
        entropy_per_layer.append(ent)

    mean_entropy = float(np.mean(entropy_per_layer))
    entropy_anomalies = detect_entropy_anomalies(entropy_per_layer, z_threshold=entropy_z_threshold)

    # Stability (compute from routing_metrics)
    from moexray.core.routing_metrics import compute_routing_stability, aggregate_stability_stats

    stability_results = compute_routing_stability(str(trace_path))
    stability_stats = aggregate_stability_stats(stability_results)

    mean_hard_stability = stability_stats.get("hard_stability", {}).get("mean", 0.0)
    mean_soft_stability = stability_stats.get("soft_stability", {}).get("mean", 0.0)

    low_stability_tokens = [
        {
            "position": r.token_position,
            "token": r.token_str,
            "hard_stability": r.hard_stability,
        }
        for r in stability_results
        if r.hard_stability < stability_threshold
    ]

    # Generate alerts
    alerts = []

    # Collapse alerts
    if collapse_result["severity"] == "critical":
        alerts.append(
            Alert(
                level="critical",
                category="collapse",
                message=f"Routing collapse: {collapse_result['ratio']:.1%} of tokens handled by top-{collapse_top_k} experts",
                details={
                    "ratio": collapse_result["ratio"],
                    "top_experts": collapse_result["top_experts"],
                },
            )
        )
    elif collapse_result["severity"] == "warning":
        alerts.append(
            Alert(
                level="warning",
                category="collapse",
                message=f"Potential collapse: {collapse_result['ratio']:.1%} of tokens handled by top-{collapse_top_k} experts",
                details={
                    "ratio": collapse_result["ratio"],
                    "top_experts": collapse_result["top_experts"],
                },
            )
        )

    # Dead experts alert
    if dead_list:
        alerts.append(
            Alert(
                level="warning",
                category="utilization",
                message=f"{len(dead_list)} experts have zero activations",
                details={"expert_ids": dead_list},
            )
        )

    # Entropy anomaly alerts
    for anomaly in entropy_anomalies:
        alerts.append(
            Alert(
                level="info",
                category="entropy",
                message=f"Layer {anomaly['layer']} has {'low' if anomaly['direction'] == 'low' else 'high'} entropy (z={anomaly['z_score']:.2f})",
                details=anomaly,
            )
        )

    # Low stability alert
    if len(low_stability_tokens) > len(steps) * 0.1:  # > 10% of tokens
        alerts.append(
            Alert(
                level="warning",
                category="stability",
                message=f"{len(low_stability_tokens)} tokens ({len(low_stability_tokens) / len(steps) * 100:.1f}%) have low routing stability",
                details={"count": len(low_stability_tokens)},
            )
        )

    # Build report
    return HealthReport(
        trace_id=trace_path.stem,
        timestamp=datetime.now().isoformat(),
        model_name=model_name,
        collapse_detected=collapse_result["detected"],
        collapse_severity=collapse_result["severity"],
        collapse_ratio=collapse_result["ratio"],
        gini_coefficient=gini,
        expert_utilization=utilization_result["utilization"],
        underutilized_experts=utilization_result["underutilized"],
        overutilized_experts=utilization_result["overutilized"],
        dead_experts_list=dead_list,
        mean_entropy=mean_entropy,
        max_entropy=float(max_entropy),
        entropy_per_layer=entropy_per_layer,
        entropy_anomalies=entropy_anomalies,
        mean_hard_stability=mean_hard_stability,
        mean_soft_stability=mean_soft_stability,
        low_stability_tokens=low_stability_tokens,
        total_tokens=len(steps),
        prompt_tokens=prompt_tokens,
        generation_tokens=gen_tokens,
        alerts=alerts,
    )
