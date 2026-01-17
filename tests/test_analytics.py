"""
Tests for Deterministic Analytics Engine

Validates:
- Metrics are reproducible
- Minimum sample size guardrails enforced
- Confidence intervals computed correctly
- No forbidden columns used
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analytics.engine import (
    AnalyticsEngine,
    compute_rate_metric,
    compute_mean_metric,
    wilson_confidence_interval,
    MIN_SAMPLE_SIZE
)
from data_gen.generator import generate_dataset


# Forbidden columns that should never appear in output
FORBIDDEN_COLUMNS = ['zip', 'postal', 'age', 'birthday', 'dob', 'ethnicity', 'race', 'gender']


@pytest.fixture
def sample_decisions():
    """Generate sample decisions for testing."""
    _, decisions = generate_dataset(n_players=500, n_days=30, seed=42)
    return decisions


@pytest.fixture
def analytics_engine(sample_decisions):
    """Create analytics engine with sample data."""
    return AnalyticsEngine(sample_decisions)


class TestReproducibility:
    """Test that deterministic metrics are reproducible."""

    def test_scoreboard_reproducible(self, analytics_engine):
        """Scoreboard should return identical results on repeated calls."""
        result1 = analytics_engine.compute_scoreboard(time_window=30)
        result2 = analytics_engine.compute_scoreboard(time_window=30)

        assert result1['overall']['total_decisions'] == result2['overall']['total_decisions']
        assert result1['overall']['success_rate']['value'] == result2['overall']['success_rate']['value']

    def test_aggregation_reproducible(self, analytics_engine):
        """Aggregations should be reproducible."""
        result1 = analytics_engine.aggregate_metrics(['decision_type'], time_window=30)
        result2 = analytics_engine.aggregate_metrics(['decision_type'], time_window=30)

        pd.testing.assert_frame_equal(result1, result2)

    def test_peer_baseline_reproducible(self, analytics_engine, sample_decisions):
        """Peer baseline should be reproducible."""
        game_id = sample_decisions['game_id'].iloc[0]

        result1 = analytics_engine.compute_peer_baseline(game_id, time_window=30)
        result2 = analytics_engine.compute_peer_baseline(game_id, time_window=30)

        assert result1 == result2


class TestGuardrails:
    """Test minimum sample size and confidence interval guardrails."""

    def test_min_sample_size_flag(self):
        """Results should flag when below minimum sample size."""
        small_series = pd.Series([True, False, True])  # n=3
        result = compute_rate_metric(small_series)

        assert result.sample_size == 3
        assert result.is_reliable == False
        assert result.sample_size < MIN_SAMPLE_SIZE

    def test_min_sample_size_reliable(self):
        """Results should be reliable when at or above minimum."""
        large_series = pd.Series([True] * 20 + [False] * 15)  # n=35
        result = compute_rate_metric(large_series)

        assert result.sample_size == 35
        assert result.is_reliable == True
        assert result.sample_size >= MIN_SAMPLE_SIZE

    def test_confidence_interval_bounds(self):
        """Confidence intervals should be within [0, 1] for rates."""
        series = pd.Series([True] * 8 + [False] * 2)  # 80% rate
        result = compute_rate_metric(series)

        assert 0 <= result.ci_lower <= result.value
        assert result.value <= result.ci_upper <= 1

    def test_wilson_interval_edge_cases(self):
        """Wilson interval should handle edge cases."""
        # 100% success rate
        lower, upper = wilson_confidence_interval(10, 10)
        assert lower > 0.5
        assert upper == 1.0 or upper > 0.9

        # 0% success rate
        lower, upper = wilson_confidence_interval(0, 10)
        assert lower == 0.0 or lower < 0.1
        assert upper < 0.5

        # Empty data
        lower, upper = wilson_confidence_interval(0, 0)
        assert lower == 0.0
        assert upper == 0.0

    def test_aggregate_includes_reliability_flag(self, analytics_engine):
        """Aggregated results should include reliability flag."""
        result = analytics_engine.aggregate_metrics(['decision_type'])

        assert 'is_reliable' in result.columns
        assert 'sample_size' in result.columns


class TestNoForbiddenColumns:
    """Test that forbidden/sensitive columns are never used."""

    def test_decisions_no_forbidden_columns(self, sample_decisions):
        """Generated decisions should not contain forbidden columns."""
        for col in FORBIDDEN_COLUMNS:
            assert col not in sample_decisions.columns.str.lower(), \
                f"Forbidden column '{col}' found in decisions"

    def test_scoreboard_no_forbidden_columns(self, analytics_engine):
        """Scoreboard output should not contain forbidden columns."""
        scoreboard = analytics_engine.compute_scoreboard()

        # Check all nested structures
        def check_keys(obj, path=""):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    assert key.lower() not in FORBIDDEN_COLUMNS, \
                        f"Forbidden column '{key}' found at {path}"
                    check_keys(value, f"{path}.{key}")
            elif isinstance(obj, list):
                for i, item in enumerate(obj):
                    check_keys(item, f"{path}[{i}]")

        check_keys(scoreboard)

    def test_aggregation_no_forbidden_columns(self, analytics_engine):
        """Aggregated metrics should not contain forbidden columns."""
        for group_by in [['game_id'], ['decision_type'], ['lifecycle_stage']]:
            result = analytics_engine.aggregate_metrics(group_by)
            for col in result.columns:
                assert col.lower() not in FORBIDDEN_COLUMNS, \
                    f"Forbidden column '{col}' in aggregation"


class TestAnomalyDetection:
    """Test anomaly detection functionality."""

    def test_anomaly_detection_runs(self, analytics_engine):
        """Anomaly detection should run without errors."""
        anomalies = analytics_engine.detect_anomalies()
        assert isinstance(anomalies, list)

    def test_anomaly_structure(self, analytics_engine):
        """Anomalies should have required fields."""
        anomalies = analytics_engine.detect_anomalies(threshold_std=1.5)

        for anomaly in anomalies:
            assert 'metric' in anomaly
            assert 'z_score' in anomaly
            assert 'direction' in anomaly
            assert 'severity' in anomaly

    def test_weekly_trends(self, analytics_engine):
        """Weekly trends should have expected columns."""
        weekly = analytics_engine.get_weekly_trends()

        assert 'week_start' in weekly.columns
        assert 'volume' in weekly.columns
        assert 'success_rate' in weekly.columns


class TestMetricComputation:
    """Test individual metric computation functions."""

    def test_rate_metric_accuracy(self):
        """Rate metric should compute accurate values."""
        series = pd.Series([True] * 7 + [False] * 3)  # 70% rate
        result = compute_rate_metric(series)

        assert result.value == 0.7
        assert result.sample_size == 10

    def test_mean_metric_accuracy(self):
        """Mean metric should compute accurate values."""
        series = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        result = compute_mean_metric(series)

        assert result.value == 30.0
        assert result.sample_size == 5

    def test_empty_series_handling(self):
        """Should handle empty series gracefully."""
        empty_series = pd.Series([], dtype=float)

        rate_result = compute_rate_metric(empty_series)
        assert rate_result.sample_size == 0
        assert rate_result.is_reliable == False

        mean_result = compute_mean_metric(empty_series)
        assert mean_result.sample_size == 0


class TestTimeFiltering:
    """Test time window filtering."""

    def test_time_filter_reduces_data(self, analytics_engine, sample_decisions):
        """Time filtering should reduce data appropriately."""
        all_data = analytics_engine.get_time_filtered_data(days=None)
        filtered_data = analytics_engine.get_time_filtered_data(days=7)

        assert len(filtered_data) <= len(all_data)

    def test_time_filter_correct_range(self, analytics_engine):
        """Filtered data should be within specified time range."""
        days = 14
        filtered = analytics_engine.get_time_filtered_data(days=days)

        if len(filtered) > 0:
            max_date = analytics_engine.df['timestamp'].max()
            min_allowed = max_date - timedelta(days=days)

            assert filtered['timestamp'].min() >= min_allowed


class TestPeerBaseline:
    """Test peer group baseline comparisons."""

    def test_peer_baseline_structure(self, analytics_engine, sample_decisions):
        """Peer baseline should have expected structure."""
        game_id = sample_decisions['game_id'].iloc[0]
        result = analytics_engine.compute_peer_baseline(game_id)

        assert 'target_game' in result
        assert 'target_genre' in result
        assert 'success_rate' in result
        assert 'target' in result['success_rate']
        assert 'peer' in result['success_rate']

    def test_peer_baseline_nonexistent_game(self, analytics_engine):
        """Should handle nonexistent game gracefully."""
        result = analytics_engine.compute_peer_baseline("nonexistent_game_xyz")
        assert 'error' in result


class TestHistoricalBaseline:
    """Test historical baseline comparisons."""

    def test_historical_baseline_structure(self, analytics_engine):
        """Historical baseline should have expected structure."""
        result = analytics_engine.compute_historical_baseline()

        assert 'current_period' in result
        assert 'comparison_period' in result
        assert 'success_rate' in result
        assert 'current' in result['success_rate']
        assert 'comparison' in result['success_rate']


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
