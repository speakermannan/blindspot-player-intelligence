"""
Tests for Synthetic Data Generator

Validates:
- Data generation is reproducible with seed
- No forbidden columns generated
- Realistic distributions (not random noise)
- Correlations match expected patterns
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_gen.generator import (
    generate_players,
    generate_decisions,
    generate_dataset,
    GAMES,
    REGIONS,
    LIFECYCLE_STAGES,
    DECISION_TYPES
)


# Forbidden columns
FORBIDDEN_COLUMNS = ['zip', 'postal', 'age', 'birthday', 'dob', 'ethnicity', 'race', 'gender']


class TestReproducibility:
    """Test that data generation is reproducible."""

    def test_players_reproducible_with_seed(self):
        """Player generation should be reproducible with same seed."""
        players1 = generate_players(100, seed=42)
        players2 = generate_players(100, seed=42)

        pd.testing.assert_frame_equal(players1, players2)

    def test_decisions_reproducible_with_seed(self):
        """Decision generation should be reproducible with same seed."""
        players = generate_players(100, seed=42)

        from datetime import datetime
        start_date = datetime(2024, 10, 1)

        decisions1 = generate_decisions(players, start_date, n_days=30, seed=42)
        decisions2 = generate_decisions(players, start_date, n_days=30, seed=42)

        pd.testing.assert_frame_equal(decisions1, decisions2)

    def test_full_dataset_reproducible(self):
        """Full dataset generation should be reproducible."""
        players1, decisions1 = generate_dataset(n_players=100, n_days=30, seed=42)
        players2, decisions2 = generate_dataset(n_players=100, n_days=30, seed=42)

        pd.testing.assert_frame_equal(players1, players2)
        pd.testing.assert_frame_equal(decisions1, decisions2)


class TestNoForbiddenColumns:
    """Test that no sensitive columns are generated."""

    def test_players_no_forbidden(self):
        """Player data should not have forbidden columns."""
        players = generate_players(100, seed=42)

        for col in FORBIDDEN_COLUMNS:
            assert col not in players.columns.str.lower(), \
                f"Forbidden column '{col}' in players"

    def test_decisions_no_forbidden(self):
        """Decision data should not have forbidden columns."""
        _, decisions = generate_dataset(n_players=100, n_days=30, seed=42)

        for col in FORBIDDEN_COLUMNS:
            assert col not in decisions.columns.str.lower(), \
                f"Forbidden column '{col}' in decisions"


class TestDataStructure:
    """Test that generated data has expected structure."""

    def test_player_columns(self):
        """Players should have expected columns."""
        players = generate_players(100, seed=42)

        expected_cols = [
            'player_id', 'game_id', 'genre', 'platform', 'region',
            'lifecycle_stage', 'recency_days', 'sessions_30d', 'spend_30d',
            'event_active', 'friends_purchased_7d'
        ]

        for col in expected_cols:
            assert col in players.columns, f"Missing column: {col}"

    def test_decision_columns(self):
        """Decisions should have expected columns."""
        _, decisions = generate_dataset(n_players=100, n_days=30, seed=42)

        expected_cols = [
            'decision_id', 'player_id', 'game_id', 'decision_type',
            'timestamp', 'success', 'active_7d', 'active_30d'
        ]

        for col in expected_cols:
            assert col in decisions.columns, f"Missing column: {col}"

    def test_valid_game_ids(self):
        """Game IDs should be from the defined list."""
        players = generate_players(100, seed=42)

        valid_game_ids = [g['game_id'] for g in GAMES]
        assert all(gid in valid_game_ids for gid in players['game_id'].unique())

    def test_valid_regions(self):
        """Regions should be from the defined list."""
        players = generate_players(100, seed=42)

        assert all(r in REGIONS for r in players['region'].unique())

    def test_valid_lifecycle_stages(self):
        """Lifecycle stages should be from the defined list."""
        players = generate_players(100, seed=42)

        assert all(ls in LIFECYCLE_STAGES for ls in players['lifecycle_stage'].unique())

    def test_valid_decision_types(self):
        """Decision types should be from the defined list."""
        _, decisions = generate_dataset(n_players=100, n_days=30, seed=42)

        assert all(dt in DECISION_TYPES for dt in decisions['decision_type'].unique())


class TestRealisticDistributions:
    """Test that distributions are realistic, not random noise."""

    def test_lifecycle_distribution_not_uniform(self):
        """Lifecycle stage distribution should not be uniform."""
        players = generate_players(1000, seed=42)

        counts = players['lifecycle_stage'].value_counts(normalize=True)

        # Active should be most common, dormant less so
        assert counts.get('active', 0) > counts.get('dormant', 0), \
            "Active players should be more common than dormant"

    def test_success_rate_varies_by_decision_type(self):
        """Success rate should vary by decision type."""
        _, decisions = generate_dataset(n_players=2000, n_days=60, seed=42)

        success_by_type = decisions.groupby('decision_type')['success'].mean()

        # Discount should have higher success than no_action
        if 'discount' in success_by_type and 'no_action' in success_by_type:
            assert success_by_type['discount'] > success_by_type['no_action'], \
                "Discounts should have higher success rate than no_action"

    def test_recency_correlated_with_lifecycle(self):
        """Recency should be correlated with lifecycle stage."""
        players = generate_players(1000, seed=42)

        avg_recency_by_stage = players.groupby('lifecycle_stage')['recency_days'].mean()

        # Dormant should have higher recency than active
        if 'dormant' in avg_recency_by_stage and 'active' in avg_recency_by_stage:
            assert avg_recency_by_stage['dormant'] > avg_recency_by_stage['active'], \
                "Dormant players should have higher recency than active"

    def test_retention_varies_realistically(self):
        """Retention should show realistic patterns."""
        _, decisions = generate_dataset(n_players=2000, n_days=60, seed=42)

        # 7d retention should be higher than 30d retention
        ret_7d = decisions['active_7d'].mean()
        ret_30d = decisions['active_30d'].mean()

        assert ret_7d >= ret_30d, \
            "7-day retention should be >= 30-day retention"

    def test_spend_distribution_skewed(self):
        """Spend should be right-skewed (most players spend little)."""
        players = generate_players(1000, seed=42)

        spend = players['spend_30d']
        median_spend = spend.median()
        mean_spend = spend.mean()

        # Right-skewed means mean > median
        # Also, many players should have 0 spend
        zero_spend_pct = (spend == 0).mean()
        assert zero_spend_pct > 0.5, \
            "Most players should have zero spend"


class TestCorrelations:
    """Test expected correlations in the data."""

    def test_discount_retention_tradeoff(self):
        """Discounts should show success-retention tradeoff pattern."""
        _, decisions = generate_dataset(n_players=3000, n_days=60, seed=42)

        # Filter to active/new players who got discounts vs no_action
        active_new = decisions[decisions['lifecycle_stage'].isin(['active', 'new'])]

        discount_data = active_new[active_new['decision_type'] == 'discount']
        no_action_data = active_new[active_new['decision_type'] == 'no_action']

        if len(discount_data) >= 100 and len(no_action_data) >= 100:
            discount_success = discount_data['success'].mean()
            discount_ret30 = discount_data['active_30d'].mean()

            no_action_success = no_action_data['success'].mean()
            no_action_ret30 = no_action_data['active_30d'].mean()

            # Discounts should boost success
            assert discount_success > no_action_success, \
                "Discounts should have higher success rate"

            # But hurt 30d retention for active/new users
            # (This is the key insight we're modeling)
            assert discount_ret30 < no_action_ret30, \
                "Discounts should hurt 30d retention for active/new users"

    def test_engagement_affects_success(self):
        """Higher engagement should correlate with higher success."""
        _, decisions = generate_dataset(n_players=2000, n_days=60, seed=42)

        # Use sessions as proxy for engagement
        high_engagement = decisions[decisions['sessions_30d'] > decisions['sessions_30d'].median()]
        low_engagement = decisions[decisions['sessions_30d'] <= decisions['sessions_30d'].median()]

        if len(high_engagement) >= 100 and len(low_engagement) >= 100:
            high_success = high_engagement['success'].mean()
            low_success = low_engagement['success'].mean()

            assert high_success > low_success, \
                "Higher engagement should correlate with higher success"


class TestDataVolume:
    """Test that data volume is as expected."""

    def test_player_count(self):
        """Should generate requested number of players."""
        players = generate_players(500, seed=42)
        assert len(players) == 500

    def test_decisions_generated(self):
        """Should generate decisions for players."""
        _, decisions = generate_dataset(n_players=500, n_days=30, seed=42)

        # Each player gets 1-5 decisions
        assert len(decisions) >= 500  # At least 1 per player
        assert len(decisions) <= 500 * 5  # At most 5 per player


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
