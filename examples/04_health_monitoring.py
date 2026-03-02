#!/usr/bin/env python3
"""
Example 4: Production Health Monitoring

This example shows how to use the production health monitoring module
to detect routing collapse and expert underutilization.
"""

from moexray.production import (
    generate_health_report,
    batch_health_summary,
    export_prometheus_metrics,
)
from pathlib import Path


def main():
    print("=" * 60)
    print("Production Health Monitoring")
    print("=" * 60)

    # Single trace health report
    trace_path = Path("traces_80/code__001.jsonl")

    print("\n1. Single Trace Health Report:")
    print("-" * 60)

    try:
        report = generate_health_report(trace_path)

        print(f"   Trace ID: {report.trace_id}")
        print(f"   Model: {report.model_name}")
        print()
        print(f"   Collapse detected: {report.collapse_detected}")
        print(f"   Collapse severity: {report.collapse_severity}")
        print(f"   Collapse ratio: {report.collapse_ratio:.1%}")
        print()
        print(f"   Gini coefficient: {report.gini_coefficient:.4f}")
        print(f"   Mean entropy: {report.mean_entropy:.3f} / {report.max_entropy:.3f} bits")
        print(f"   Mean hard stability: {report.mean_hard_stability:.4f}")
        print()
        print(f"   Underutilized experts: {len(report.underutilized_experts)}")
        print(f"   Overutilized experts: {len(report.overutilized_experts)}")
        print(f"   Dead experts: {len(report.dead_experts_list)}")
        print()
        print(f"   Total alerts: {len(report.alerts)}")

        for alert in report.alerts[:3]:  # Show first 3 alerts
            print(f"     [{alert.level.upper()}] {alert.category}: {alert.message}")

    except FileNotFoundError:
        print("   [Trace file not found - run with actual trace data]")

    # Prometheus export
    print("\n2. Prometheus Export Format:")
    print("-" * 60)

    try:
        prom_output = export_prometheus_metrics(report)
        print(prom_output[:500] + "..." if len(prom_output) > 500 else prom_output)
    except:
        print("   [Export requires health report from trace]")

    # Batch health summary
    print("\n3. Batch Health Summary:")
    print("-" * 60)

    traces_dir = Path("traces_80")
    if traces_dir.exists():
        trace_files = sorted(traces_dir.glob("*.jsonl"))[:10]  # First 10
        if trace_files:
            summary = batch_health_summary(trace_files)

            print(f"   Traces processed: {summary.num_traces}")
            print(f"   Traces with collapse: {summary.traces_with_collapse}")
            print(f"   Mean Gini: {summary.mean_gini:.4f} ± {summary.std_gini:.4f}")
            print(f"   Mean entropy: {summary.mean_entropy:.3f} ± {summary.std_entropy:.3f}")
            print(f"   Total alerts: {summary.total_alerts}")
    else:
        print("   [traces_80 directory not found]")


if __name__ == "__main__":
    main()
