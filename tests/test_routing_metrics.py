"""Tests for MoE-XRay."""

import pytest
import numpy as np
from pathlib import Path
import json
import tempfile


class TestRoutingMetrics:
    """Tests for core routing metrics."""

    def test_routing_entropy_uniform_distribution(self):
        """Test that uniform distribution has max entropy."""
        from moexray.core.metrics import routing_entropy

        probs = np.ones(64) / 64
        entropy = routing_entropy(probs)
        assert np.isclose(entropy, 6.0, atol=0.01)

    def test_routing_entropy_deterministic(self):
        """Test that deterministic routing has zero entropy."""
        from moexray.core.metrics import routing_entropy

        probs = np.zeros(64)
        probs[0] = 1.0
        entropy = routing_entropy(probs)
        assert entropy == 0.0

    def test_routing_entropy_batch(self):
        """Test entropy computation for batch of distributions."""
        from moexray.core.metrics import routing_entropy

        probs = np.array([np.ones(64) / 64, np.zeros(64)])
        probs[1, 0] = 1.0
        entropy = routing_entropy(probs)
        assert np.isclose(entropy, 3.0, atol=0.01)

    def test_routing_entropy_empty(self):
        """Test entropy with empty array."""
        from moexray.core.metrics import routing_entropy

        probs = np.zeros(64)
        entropy = routing_entropy(probs)
        assert entropy == 0.0

    def test_load_balance_gini_perfect_balance(self):
        """Test that equal distribution has zero Gini."""
        from moexray.core.metrics import load_balance_gini

        counts = np.ones(64) * 100
        gini = load_balance_gini(counts)
        assert gini == 0.0

    def test_load_balance_gini_maximal_imbalance(self):
        """Test that single expert usage has Gini near 1."""
        from moexray.core.metrics import load_balance_gini

        counts = np.zeros(64)
        counts[0] = 100
        gini = load_balance_gini(counts)
        assert gini > 0.9

    def test_load_balance_gini_empty(self):
        """Test Gini with zero counts."""
        from moexray.core.metrics import load_balance_gini

        counts = np.zeros(64)
        gini = load_balance_gini(counts)
        assert gini == 0.0

    def test_load_balance_gini_partial_imbalance(self):
        """Test Gini with moderate imbalance."""
        from moexray.core.metrics import load_balance_gini

        counts = np.arange(64).astype(float)
        gini = load_balance_gini(counts)
        assert 0.3 < gini < 0.5

    def test_dead_experts_detection(self):
        """Test detection of dead experts."""
        from moexray.core.metrics import dead_experts

        counts = np.zeros(64)
        counts[0] = 100
        counts[1] = 50

        dead = dead_experts(counts, threshold=0)
        assert len(dead) == 62
        assert 0 not in dead
        assert 1 not in dead

    def test_dead_experts_with_threshold(self):
        """Test detection of near-dead experts with threshold."""
        from moexray.core.metrics import dead_experts

        counts = np.zeros(64)
        counts[0] = 100
        counts[1] = 5
        counts[2] = 2

        dead = dead_experts(counts, threshold=3)
        assert 2 in dead
        assert 1 not in dead

    def test_expert_overlap_jaccard_identical(self):
        """Test Jaccard similarity for identical usage."""
        from moexray.core.metrics import expert_overlap_jaccard

        counts_a = np.array([10, 20, 30, 0, 0])
        counts_b = np.array([10, 20, 30, 0, 0])
        jaccard = expert_overlap_jaccard(counts_a, counts_b)
        assert jaccard == 1.0

    def test_expert_overlap_jaccard_disjoint(self):
        """Test Jaccard similarity for disjoint usage."""
        from moexray.core.metrics import expert_overlap_jaccard

        counts_a = np.array([10, 0, 0, 0, 0])
        counts_b = np.array([0, 0, 0, 10, 0])
        jaccard = expert_overlap_jaccard(counts_a, counts_b)
        assert jaccard == 0.0

    def test_expert_overlap_jaccard_partial(self):
        """Test Jaccard similarity for partial overlap."""
        from moexray.core.metrics import expert_overlap_jaccard

        counts_a = np.array([10, 20, 0, 0, 0])
        counts_b = np.array([10, 0, 30, 0, 0])
        jaccard = expert_overlap_jaccard(counts_a, counts_b)
        assert 0 < jaccard < 1

    def test_expert_overlap_jaccard_both_empty(self):
        """Test Jaccard when both arrays are empty."""
        from moexray.core.metrics import expert_overlap_jaccard

        counts_a = np.zeros(5)
        counts_b = np.zeros(5)
        jaccard = expert_overlap_jaccard(counts_a, counts_b)
        assert jaccard == 1.0


class TestRoutingSignature:
    """Tests for routing signature computation."""

    def test_signature_normalization(self):
        """Test that signature vector is L2-normalized."""
        from moexray.core.routing_metrics import RoutingSignature

        vector = np.random.rand(1024)
        vector = vector / np.linalg.norm(vector)
        sig = RoutingSignature(
            vector=vector,
            num_layers=16,
            num_experts=64,
            normalized=True,
        )
        norm = np.linalg.norm(sig.vector)
        assert np.isclose(norm, 1.0, atol=1e-6)

    def test_signature_cosine_similarity_self(self):
        """Test that self-similarity is 1.0."""
        from moexray.core.routing_metrics import RoutingSignature

        vector = np.random.rand(1024)
        vector = vector / np.linalg.norm(vector)
        sig = RoutingSignature(
            vector=vector,
            num_layers=16,
            num_experts=64,
            normalized=True,
        )
        similarity = sig.cosine_similarity(sig)
        assert np.isclose(similarity, 1.0, atol=1e-6)

    def test_signature_cosine_similarity_orthogonal(self):
        """Test similarity for orthogonal vectors."""
        from moexray.core.routing_metrics import RoutingSignature

        vector_a = np.zeros(1024)
        vector_a[0] = 1.0
        vector_b = np.zeros(1024)
        vector_b[1] = 1.0

        sig_a = RoutingSignature(vector=vector_a, num_layers=16, num_experts=64, normalized=True)
        sig_b = RoutingSignature(vector=vector_b, num_layers=16, num_experts=64, normalized=True)

        similarity = sig_a.cosine_similarity(sig_b)
        assert np.isclose(similarity, 0.0, atol=1e-6)

    def test_signature_euclidean_distance(self):
        """Test Euclidean distance computation."""
        from moexray.core.routing_metrics import RoutingSignature

        vector_a = np.zeros(1024)
        vector_a[0] = 1.0
        vector_b = np.zeros(1024)
        vector_b[0] = 0.6
        vector_b[1] = 0.8

        sig_a = RoutingSignature(vector=vector_a, num_layers=16, num_experts=64, normalized=True)
        sig_b = RoutingSignature(vector=vector_b, num_layers=16, num_experts=64, normalized=True)

        distance = sig_a.euclidean_distance(sig_b)
        expected = np.sqrt(0.4**2 + 0.8**2)
        assert np.isclose(distance, expected, atol=1e-6)


class TestHealthMonitor:
    """Tests for health monitoring functions."""

    def test_detect_collapse_no_collapse(self):
        """Test collapse detection with balanced routing."""
        from moexray.production.health_monitor import detect_collapse

        counts = np.ones(64) * 100
        result = detect_collapse(counts, top_k=8)
        assert result["detected"] is False
        assert result["severity"] == "none"

    def test_detect_collapse_critical(self):
        """Test collapse detection with collapsed routing."""
        from moexray.production.health_monitor import detect_collapse

        counts = np.zeros(64)
        counts[:8] = 100
        counts[8:] = 1

        result = detect_collapse(counts, top_k=8, critical_threshold=0.8)
        assert result["detected"] is True
        assert result["severity"] == "critical"

    def test_detect_collapse_warning(self):
        """Test collapse detection at warning level."""
        from moexray.production.health_monitor import detect_collapse

        counts = np.zeros(64)
        counts[:8] = 550
        counts[8:] = 50

        result = detect_collapse(counts, top_k=8, warning_threshold=0.5, critical_threshold=0.9)
        assert result["severity"] == "warning"

    def test_compute_expert_utilization(self):
        """Test expert utilization computation."""
        from moexray.production.health_monitor import compute_expert_utilization

        counts = np.zeros(64)
        counts[0] = 50
        counts[1] = 30
        counts[2] = 20

        result = compute_expert_utilization(counts)

        assert result["utilization"][0] == 0.5
        assert result["utilization"][1] == 0.3
        assert result["utilization"][2] == 0.2

    def test_compute_expert_utilization_empty(self):
        """Test utilization with zero counts."""
        from moexray.production.health_monitor import compute_expert_utilization

        counts = np.zeros(64)
        result = compute_expert_utilization(counts)

        for util in result["utilization"].values():
            assert util == 0.0

    def test_detect_entropy_anomalies(self):
        """Test entropy anomaly detection."""
        from moexray.production.health_monitor import detect_entropy_anomalies

        entropy_per_layer = [5.0] * 14 + [1.0, 5.0]
        anomalies = detect_entropy_anomalies(entropy_per_layer, z_threshold=2.0)

        assert len(anomalies) == 1
        assert anomalies[0]["layer"] == 14

    def test_detect_entropy_anomalies_none(self):
        """Test entropy anomaly detection with no anomalies."""
        from moexray.production.health_monitor import detect_entropy_anomalies

        entropy_per_layer = [5.0] * 16
        anomalies = detect_entropy_anomalies(entropy_per_layer, z_threshold=2.0)

        assert len(anomalies) == 0


class TestProductionExport:
    """Tests for production export functions."""

    def test_export_json_metrics(self):
        """Test JSON export format."""
        from moexray.production.export import export_json_metrics
        from moexray.production.health_monitor import HealthReport

        report = HealthReport(
            trace_id="test",
            timestamp="2026-01-01T00:00:00",
            model_name="test-model",
            collapse_detected=False,
            collapse_severity="none",
            collapse_ratio=0.3,
            gini_coefficient=0.15,
            expert_utilization={},
            underutilized_experts=[],
            overutilized_experts=[],
            dead_experts_list=[],
            mean_entropy=5.5,
            max_entropy=6.0,
            entropy_per_layer=[5.5] * 16,
            entropy_anomalies=[],
            mean_hard_stability=0.02,
            mean_soft_stability=0.05,
            low_stability_tokens=[],
            total_tokens=100,
            prompt_tokens=50,
            generation_tokens=50,
            alerts=[],
        )

        result = export_json_metrics(report)
        assert result["trace_id"] == "test"
        assert result["collapse"]["detected"] is False

    def test_export_prometheus_metrics(self):
        """Test Prometheus export format."""
        from moexray.production.export import export_prometheus_metrics
        from moexray.production.health_monitor import HealthReport, Alert

        report = HealthReport(
            trace_id="test_trace",
            timestamp="2026-01-01T00:00:00",
            model_name="test-model",
            collapse_detected=False,
            collapse_severity="none",
            collapse_ratio=0.34,
            gini_coefficient=0.156,
            expert_utilization={},
            underutilized_experts=[1, 2],
            overutilized_experts=[],
            dead_experts_list=[],
            mean_entropy=5.246,
            max_entropy=6.0,
            entropy_per_layer=[5.2] * 16,
            entropy_anomalies=[],
            mean_hard_stability=0.02,
            mean_soft_stability=0.05,
            low_stability_tokens=[],
            total_tokens=100,
            prompt_tokens=50,
            generation_tokens=50,
            alerts=[Alert(level="warning", category="test", message="test alert", details={})],
        )

        output = export_prometheus_metrics(report)

        assert "moe_routing_gini_coefficient" in output
        assert "moe_routing_entropy_mean" in output
        assert 'trace_id="test_trace"' in output
        assert "0.156000" in output


class TestSuiteAnalysis:
    """Tests for suite analysis functions."""

    def test_compute_statistical_test(self):
        """Test statistical test computation."""
        from moexray.analysis.suite_analysis import compute_statistical_test

        within = np.array([0.8, 0.85, 0.9, 0.82, 0.88])
        across = np.array([0.5, 0.55, 0.6, 0.52, 0.58])

        result = compute_statistical_test(within, across)

        assert result["within"]["mean"] > result["across"]["mean"]
        assert result["difference"] > 0
        assert result["cohens_d"] > 0
        assert result["t_test"]["p_value"] < 0.05

    def test_compute_statistical_test_no_difference(self):
        """Test statistical test with no difference."""
        from moexray.analysis.suite_analysis import compute_statistical_test

        within = np.array([0.7, 0.72, 0.68, 0.71, 0.69])
        across = np.array([0.7, 0.72, 0.68, 0.71, 0.69])

        result = compute_statistical_test(within, across)

        assert np.isclose(result["difference"], 0.0, atol=0.01)
        assert result["cohens_d"] < 0.1


class TestSanityChecks:
    """Tests for sanity check functions."""

    def test_analyze_token_length_balance(self):
        """Test token length balance analysis."""
        from moexray.analysis.sanity_checks import analyze_token_length_balance

        traces = [
            {"category": "code", "steps": [{"token": i} for i in range(80)], "num_tokens": 80},
            {"category": "math", "steps": [{"token": i} for i in range(82)], "num_tokens": 82},
            {"category": "story", "steps": [{"token": i} for i in range(78)], "num_tokens": 78},
        ]

        result = analyze_token_length_balance(traces)

        assert "categories" in result
        assert "anova" in result
        assert "code" in result
        assert "math" in result
        assert "story" in result
        assert result["code"]["mean"] == 80.0
        assert result["math"]["mean"] == 82.0
        assert result["story"]["mean"] == 78.0

    def test_analyze_token_length_balance_uniform(self):
        """Test length balance with uniform lengths."""
        from moexray.analysis.sanity_checks import analyze_token_length_balance

        traces = [
            {"category": "code", "steps": [{"token": i} for i in range(80)], "num_tokens": 80},
            {"category": "code", "steps": [{"token": i} for i in range(80)], "num_tokens": 80},
            {"category": "math", "steps": [{"token": i} for i in range(80)], "num_tokens": 80},
        ]

        result = analyze_token_length_balance(traces)

        assert result["code"]["std"] == 0.0
        assert result["math"]["std"] == 0.0
        assert result["anova"]["significant_difference"] == False


class TestIntegration:
    """Integration tests with sample traces."""

    @pytest.fixture
    def sample_trace_path(self, tmp_path):
        """Create a sample trace file for testing."""
        trace_path = tmp_path / "test_trace.jsonl"

        with open(trace_path, "w") as f:
            f.write(
                json.dumps(
                    {
                        "type": "meta",
                        "meta": {
                            "num_layers": 16,
                            "num_experts": 64,
                            "model_id": "test-model",
                            "quant": "4bit",
                            "top_k_experts": 8,
                            "prompt": "Test prompt",
                        },
                    }
                )
                + "\n"
            )

            for i in range(20):
                experts = [int(x) for x in np.random.choice(64, 8, replace=False)]
                probs = [float(x) for x in np.random.dirichlet(np.ones(8))]
                step = {
                    "type": "step",
                    "step": {
                        "token_position": i,
                        "token_str": f"token_{i}",
                        "step_type": "prompt" if i < 10 else "gen",
                        "topk_experts": [experts for _ in range(16)],
                        "topk_probs": [probs for _ in range(16)],
                    },
                }
                f.write(json.dumps(step) + "\n")

        return trace_path

    def test_generate_health_report(self, sample_trace_path):
        """Test full health report generation."""
        from moexray.production.health_monitor import generate_health_report

        report = generate_health_report(sample_trace_path)

        assert report.trace_id == "test_trace"
        assert report.total_tokens == 20
        assert report.prompt_tokens == 10
        assert report.generation_tokens == 10
        assert report.gini_coefficient >= 0
        assert report.mean_entropy > 0

    def test_compute_routing_signature_from_trace(self, sample_trace_path):
        """Test computing signature from trace file."""
        from moexray.core.routing_metrics import compute_routing_signature

        sig = compute_routing_signature(sample_trace_path)

        assert sig.vector.shape == (1024,)
        assert sig.num_layers == 16
        assert sig.num_experts == 64
        assert np.isclose(np.linalg.norm(sig.vector), 1.0, atol=1e-6)

    def test_compute_routing_stability_from_trace(self, sample_trace_path):
        """Test computing stability from trace file."""
        from moexray.core.routing_metrics import (
            compute_routing_stability,
            aggregate_stability_stats,
        )

        results = compute_routing_stability(str(sample_trace_path))
        stats = aggregate_stability_stats(results)

        assert len(results) == 20
        assert "hard" in stats
        assert "soft" in stats
        assert stats["hard"]["mean"] >= 0
        assert stats["hard"]["mean"] <= 1
