"""
Blind Spot 2 - Streamlit Application

Analytics + Insight dashboard for understanding decision effectiveness
across games, segments, and time windows.

CTO-Ready UI: High contrast, clear labels, robust KPIs, professional styling.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analytics.engine import AnalyticsEngine, load_decisions, MIN_SAMPLE_SIZE
from ai.insights import AIInsightsEngine

# Page config
st.set_page_config(
    page_title="Blind Spot 2",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean, high-contrast CSS
st.markdown("""
<style>
    /* Global text styling - ensure dark text for readability */
    .main-header {
        font-size: 1.75rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 0.95rem;
        color: #374151;
        margin-bottom: 1.5rem;
        font-weight: 400;
    }

    /* Section headers */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #111827;
        margin-bottom: 0.5rem;
    }
    .section-description {
        font-size: 0.85rem;
        color: #4b5563;
        margin-bottom: 1rem;
        line-height: 1.4;
    }

    /* KPI Cards - clean white with dark text */
    .kpi-card {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 1rem;
        height: 100%;
    }
    .kpi-title {
        font-size: 0.75rem;
        font-weight: 600;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 0.25rem;
    }
    .kpi-sublabel {
        font-size: 0.75rem;
        color: #6b7280;
        line-height: 1.3;
    }
    .kpi-delta-positive {
        font-size: 0.8rem;
        color: #059669;
        font-weight: 500;
    }
    .kpi-delta-negative {
        font-size: 0.8rem;
        color: #dc2626;
        font-weight: 500;
    }
    .kpi-delta-neutral {
        font-size: 0.8rem;
        color: #6b7280;
        font-weight: 500;
    }

    /* Definitions panel */
    .definitions-panel {
        background-color: #f9fafb;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .definitions-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: #374151;
        margin-bottom: 0.5rem;
    }
    .definitions-list {
        font-size: 0.75rem;
        color: #4b5563;
        line-height: 1.6;
        margin: 0;
        padding-left: 1rem;
    }

    /* Anomaly cards - high contrast */
    .anomaly-high {
        background-color: #fef2f2;
        border-left: 4px solid #dc2626;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 6px 6px 0;
        color: #111827;
    }
    .anomaly-high strong {
        color: #991b1b;
    }
    .anomaly-medium {
        background-color: #fffbeb;
        border-left: 4px solid #d97706;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 6px 6px 0;
        color: #111827;
    }
    .anomaly-medium strong {
        color: #92400e;
    }

    /* Insight boxes */
    .insight-box {
        background-color: #f0fdf4;
        border: 1px solid #bbf7d0;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.75rem 0;
        color: #111827;
    }
    .insight-box strong {
        color: #166534;
    }
    .insight-box small {
        color: #4b5563;
    }

    /* Pattern cards */
    .pattern-card {
        background-color: #f8fafc;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid #6366f1;
        color: #111827;
    }
    .pattern-card strong {
        color: #3730a3;
    }
    .pattern-card small {
        color: #4b5563;
    }

    /* Chart helper text */
    .chart-helper {
        font-size: 0.75rem;
        color: #6b7280;
        font-style: italic;
        margin-bottom: 0.5rem;
    }

    /* Table improvements */
    .dataframe {
        font-size: 0.85rem;
    }

    /* Warning/info boxes - ensure readable */
    .stAlert {
        color: #111827;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load the decisions data."""
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'decisions.csv')
    if os.path.exists(data_path):
        return load_decisions(data_path)
    return None


def format_pct(value, decimals=1):
    """Format as percentage."""
    if value is None:
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def render_kpi_card(title: str, value: str, sublabel: str, delta: str = None, delta_type: str = "neutral"):
    """Render a single KPI card with consistent styling."""
    delta_class = f"kpi-delta-{delta_type}"
    delta_html = f'<div class="{delta_class}">{delta}</div>' if delta else ""

    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
        <div class="kpi-sublabel">{sublabel}</div>
    </div>
    """, unsafe_allow_html=True)


def render_definitions_panel():
    """Render the definitions/contract panel."""
    with st.expander("📋 Definitions & Methodology", expanded=False):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            **Metrics**
            - **Success**: Decision led to desired outcome (purchase, conversion, engagement)
            - **Retention 7d**: Player was active within 7 days after decision
            - **Retention 30d**: Player was active within 30 days after decision
            """)

        with col2:
            st.markdown(f"""
            **Methodology**
            - **Min Sample Size**: n ≥ {MIN_SAMPLE_SIZE} required for reliable metrics
            - **Confidence Intervals**: 95% Wilson score intervals on all rates
            - **Insights**: Descriptive correlations only, not causal claims
            """)


def render_scoreboard(engine: AnalyticsEngine, time_window: int):
    """Render the main scoreboard view."""

    # Section header
    st.markdown('<div class="section-header">Key Performance Indicators</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">Top-level metrics for the current filter selection. All rates include 95% confidence intervals.</div>', unsafe_allow_html=True)

    scoreboard = engine.compute_scoreboard(time_window)
    overall = scoreboard['overall']

    # KPI Row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        total = overall.get('total_decisions', 0)
        render_kpi_card(
            title="Total Decisions",
            value=f"{total:,}",
            sublabel="Count of decisions in current filters"
        )

    with col2:
        success = overall.get('success_rate', {})
        success_val = success.get('value')
        is_reliable = success.get('is_reliable', False)

        if success_val is not None:
            ci_text = f"95% CI: [{format_pct(success.get('ci_lower'))} – {format_pct(success.get('ci_upper'))}]"
            sublabel = ci_text if is_reliable else f"⚠️ n < {MIN_SAMPLE_SIZE}, interpret with caution"
            render_kpi_card(
                title="Success Rate",
                value=format_pct(success_val),
                sublabel=sublabel
            )
        else:
            render_kpi_card(
                title="Success Rate",
                value="No data",
                sublabel="No decisions match current filters"
            )

    with col3:
        by_dt = pd.DataFrame(scoreboard.get('by_decision_type', []))
        if len(by_dt) > 0 and 'is_reliable' in by_dt.columns:
            reliable_dt = by_dt[by_dt['is_reliable']]
            if len(reliable_dt) > 0:
                best_dt = reliable_dt.loc[reliable_dt['success_rate'].idxmax()]
                render_kpi_card(
                    title="Best Decision Type",
                    value=best_dt['decision_type'],
                    sublabel=f"Highest success rate (n ≥ {MIN_SAMPLE_SIZE})",
                    delta=f"{best_dt['success_rate']:.1%} success",
                    delta_type="positive"
                )
            else:
                render_kpi_card(
                    title="Best Decision Type",
                    value="Insufficient sample",
                    sublabel=f"No decision type has n ≥ {MIN_SAMPLE_SIZE}"
                )
        else:
            render_kpi_card(
                title="Best Decision Type",
                value="No data",
                sublabel="No decision type data available"
            )

    with col4:
        by_lc = pd.DataFrame(scoreboard.get('by_lifecycle', []))
        if len(by_lc) > 0 and 'is_reliable' in by_lc.columns:
            reliable_lc = by_lc[by_lc['is_reliable']]
            if len(reliable_lc) > 0:
                worst_lc = reliable_lc.loc[reliable_lc['success_rate'].idxmin()]
                render_kpi_card(
                    title="Lowest Lifecycle Stage",
                    value=worst_lc['lifecycle_stage'],
                    sublabel=f"Lowest success rate (n ≥ {MIN_SAMPLE_SIZE})",
                    delta=f"{worst_lc['success_rate']:.1%} success",
                    delta_type="negative"
                )
            else:
                render_kpi_card(
                    title="Lowest Lifecycle Stage",
                    value="Insufficient sample",
                    sublabel=f"No lifecycle stage has n ≥ {MIN_SAMPLE_SIZE}"
                )
        else:
            render_kpi_card(
                title="Lowest Lifecycle Stage",
                value="No data",
                sublabel="No lifecycle stage data available"
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Definitions panel
    render_definitions_panel()

    st.divider()

    # By Decision Type
    st.markdown('<div class="section-header">Performance by Decision Type</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">Compare success and retention rates across decision types (discount, winback, premium offer, no action).</div>', unsafe_allow_html=True)

    by_dt = pd.DataFrame(scoreboard.get('by_decision_type', []))
    if len(by_dt) > 0:
        st.markdown('<div class="chart-helper">📊 Grouped bars show success rate, 7-day retention, and 30-day retention for each decision type.</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])

        with col1:
            fig = px.bar(
                by_dt,
                x='decision_type',
                y=['success_rate', 'retention_7d_rate', 'retention_30d_rate'],
                barmode='group',
                labels={
                    'value': 'Rate',
                    'variable': 'Metric',
                    'decision_type': 'Decision Type'
                },
                color_discrete_map={
                    'success_rate': '#6366f1',
                    'retention_7d_rate': '#22c55e',
                    'retention_30d_rate': '#0ea5e9'
                }
            )
            fig.update_layout(
                height=320,
                margin=dict(l=40, r=20, t=40, b=40),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    title=None
                ),
                yaxis_title="Rate (0-1)",
                xaxis_title="Decision Type",
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(color='#111827')
            )
            fig.update_xaxes(showgrid=False)
            fig.update_yaxes(showgrid=True, gridcolor='#e5e7eb')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            display_df = by_dt[['decision_type', 'decision_volume', 'success_rate', 'is_reliable']].copy()
            display_df['success_rate'] = display_df['success_rate'].apply(lambda x: f"{x:.1%}")
            display_df['is_reliable'] = display_df['is_reliable'].apply(lambda x: "✓" if x else "⚠️")
            display_df.columns = ['Type', 'Volume', 'Success', 'Reliable']
            st.dataframe(display_df, hide_index=True, use_container_width=True)
    else:
        st.info("No decision type data available for current filters.")

    st.divider()

    # By Lifecycle Stage
    st.markdown('<div class="section-header">Performance by Lifecycle Stage</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">How decisions perform across player lifecycle stages (new, active, at-risk, dormant, reactivated).</div>', unsafe_allow_html=True)

    by_lc = pd.DataFrame(scoreboard.get('by_lifecycle', []))
    if len(by_lc) > 0:
        st.markdown('<div class="chart-helper">📊 Bar height = success rate. Color intensity = 30-day retention rate.</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])

        with col1:
            fig = px.bar(
                by_lc,
                x='lifecycle_stage',
                y='success_rate',
                color='retention_30d_rate',
                labels={
                    'success_rate': 'Success Rate',
                    'retention_30d_rate': '30d Retention',
                    'lifecycle_stage': 'Lifecycle Stage'
                },
                color_continuous_scale='Blues'
            )
            fig.update_layout(
                height=320,
                margin=dict(l=40, r=20, t=40, b=40),
                yaxis_title="Success Rate",
                xaxis_title="Lifecycle Stage",
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(color='#111827'),
                coloraxis_colorbar=dict(title="30d Ret.")
            )
            fig.update_xaxes(showgrid=False)
            fig.update_yaxes(showgrid=True, gridcolor='#e5e7eb')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            stage_order = ['new', 'active', 'at_risk', 'dormant', 'reactivated']
            by_lc_sorted = by_lc.copy()
            by_lc_sorted['lifecycle_stage'] = pd.Categorical(
                by_lc_sorted['lifecycle_stage'],
                categories=stage_order,
                ordered=True
            )
            by_lc_sorted = by_lc_sorted.sort_values('lifecycle_stage')

            display_df = by_lc_sorted[['lifecycle_stage', 'decision_volume', 'success_rate', 'retention_30d_rate']].copy()
            display_df['success_rate'] = display_df['success_rate'].apply(lambda x: f"{x:.1%}")
            display_df['retention_30d_rate'] = display_df['retention_30d_rate'].apply(lambda x: f"{x:.1%}")
            display_df.columns = ['Stage', 'Volume', 'Success', 'Ret 30d']
            st.dataframe(display_df, hide_index=True, use_container_width=True)
    else:
        st.info("No lifecycle data available for current filters.")

    st.divider()

    # Top/Bottom performers
    st.markdown('<div class="section-header">Top & Bottom Performers</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">Cohorts with highest and lowest success rates (game × lifecycle × decision type). Only cohorts with n ≥ 30 shown.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🏆 Top 5 Performers**")
        top_df = pd.DataFrame(scoreboard.get('top_performers', []))
        if len(top_df) > 0:
            top_df['success_rate'] = top_df['success_rate'].apply(lambda x: f"{x:.1%}")
            st.dataframe(top_df, hide_index=True, use_container_width=True)
        else:
            st.info("Insufficient data for reliable top performers (n ≥ 30 required).")

    with col2:
        st.markdown("**📉 Bottom 5 Performers**")
        bottom_df = pd.DataFrame(scoreboard.get('bottom_performers', []))
        if len(bottom_df) > 0:
            bottom_df['success_rate'] = bottom_df['success_rate'].apply(lambda x: f"{x:.1%}")
            st.dataframe(bottom_df, hide_index=True, use_container_width=True)
        else:
            st.info("Insufficient data for reliable bottom performers (n ≥ 30 required).")


def render_comparisons(engine: AnalyticsEngine, time_window: int, selected_game: str):
    """Render cohort comparison views."""

    # Section intro
    st.markdown('<div class="section-header">Cohort Comparisons</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">Compare performance against peer groups (same genre) and historical baselines (week-over-week).</div>', unsafe_allow_html=True)

    # Peer comparison
    st.markdown("### Peer Group Comparison")
    st.markdown('<div class="chart-helper">📊 Compare selected game against other games in the same genre.</div>', unsafe_allow_html=True)

    peer_comparison = engine.compute_peer_baseline(selected_game, time_window)

    if 'error' not in peer_comparison:
        col1, col2, col3 = st.columns(3)

        with col1:
            target_val = peer_comparison['success_rate']['target']['value']
            render_kpi_card(
                title=f"{selected_game}",
                value=format_pct(target_val),
                sublabel="Success rate for selected game"
            )

        with col2:
            peer_val = peer_comparison['success_rate']['peer']['value']
            render_kpi_card(
                title=f"{peer_comparison['target_genre']} Peers",
                value=format_pct(peer_val),
                sublabel="Avg success rate for same-genre games"
            )

        with col3:
            delta = peer_comparison['success_rate'].get('delta_pct')
            if delta is not None:
                delta_type = "positive" if delta > 0 else "negative" if delta < 0 else "neutral"
                render_kpi_card(
                    title="Delta vs Peers",
                    value=f"{delta:+.1f}%",
                    sublabel="Percentage point difference",
                    delta_type=delta_type
                )
            else:
                render_kpi_card(
                    title="Delta vs Peers",
                    value="N/A",
                    sublabel="Insufficient peer data"
                )

        if not peer_comparison.get('peer_reliable'):
            st.warning(f"⚠️ Peer group has fewer than {MIN_SAMPLE_SIZE} decisions. Comparison may be unreliable.")
    else:
        st.warning(f"Cannot compute peer comparison: {peer_comparison.get('error', 'Unknown error')}")

    st.divider()

    # Historical comparison
    st.markdown("### Historical Comparison")
    st.markdown('<div class="chart-helper">📊 Compare recent 2 weeks against prior 4 weeks baseline.</div>', unsafe_allow_html=True)

    hist_comparison = engine.compute_historical_baseline(current_weeks=2, comparison_weeks=4)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"**Current Period**")
        st.markdown(f"{hist_comparison['current_period']['start']} → {hist_comparison['current_period']['end']}")
        current_success = hist_comparison['success_rate']['current']['value']
        render_kpi_card(
            title="Current Success Rate",
            value=format_pct(current_success),
            sublabel=f"{hist_comparison['current_period']['volume']:,} decisions"
        )

    with col2:
        st.markdown(f"**Comparison Period**")
        st.markdown(f"{hist_comparison['comparison_period']['start']} → {hist_comparison['comparison_period']['end']}")
        delta_pct = hist_comparison['success_rate'].get('delta_pct')
        if delta_pct is not None:
            delta_type = "positive" if delta_pct > 0 else "negative" if delta_pct < 0 else "neutral"
            render_kpi_card(
                title="Change vs Baseline",
                value=f"{delta_pct:+.1f}%",
                sublabel=f"{hist_comparison['comparison_period']['volume']:,} decisions in baseline",
                delta_type=delta_type
            )
        else:
            render_kpi_card(
                title="Change vs Baseline",
                value="N/A",
                sublabel="Insufficient historical data"
            )

    if not hist_comparison.get('comparison_reliable'):
        st.warning("⚠️ Historical comparison period has limited data. Results may be unreliable.")

    st.divider()

    # Cohort uplift/decline
    st.markdown("### Cohort Performance vs Baseline")
    st.markdown('<div class="chart-helper">📊 How each cohort deviates from the overall average success rate.</div>', unsafe_allow_html=True)

    dimension = st.selectbox(
        "Compare by dimension",
        ['decision_type', 'lifecycle_stage', 'genre', 'game_id'],
        index=0,
        help="Select which dimension to break down"
    )

    cohort_df = engine.compute_cohort_comparison(dimension, time_window)

    if len(cohort_df) > 0:
        fig = go.Figure()

        colors = cohort_df['success_rate_delta'].apply(
            lambda x: '#22c55e' if x > 0 else '#ef4444' if x < 0 else '#6b7280'
        ).tolist()

        fig.add_trace(go.Bar(
            x=cohort_df[dimension],
            y=cohort_df['success_rate_delta'],
            marker_color=colors,
            text=cohort_df['success_rate_delta'].apply(lambda x: f"{x:+.1%}"),
            textposition='outside'
        ))

        fig.add_hline(y=0, line_dash="dash", line_color="#9ca3af")

        fig.update_layout(
            title=f"Success Rate Delta vs Overall Baseline",
            yaxis_title="Delta (percentage points)",
            xaxis_title=dimension.replace('_', ' ').title(),
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(color='#111827'),
            showlegend=False
        )
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=True, gridcolor='#e5e7eb')

        st.plotly_chart(fig, use_container_width=True)

        with st.expander("View detailed data"):
            display_cols = [dimension, 'decision_volume', 'success_rate', 'success_rate_delta',
                           'retention_7d_rate', 'retention_7d_delta', 'is_reliable']
            available_cols = [c for c in display_cols if c in cohort_df.columns]
            st.dataframe(cohort_df[available_cols], hide_index=True, use_container_width=True)
    else:
        st.info("No cohort data available for current filters.")


def render_anomalies(engine: AnalyticsEngine):
    """Render anomaly detection view."""

    # Section intro
    st.markdown('<div class="section-header">Anomaly Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">Statistical detection of unusual changes in key metrics. Anomalies are flagged when values deviate &gt;2 standard deviations from historical average.</div>', unsafe_allow_html=True)

    anomalies = engine.detect_anomalies(threshold_std=2.0)

    if len(anomalies) == 0:
        st.success("✅ No significant anomalies detected in recent data. All metrics within normal ranges.")

    else:
        st.warning(f"⚠️ Found {len(anomalies)} potential anomalies requiring attention")

        high_severity = [a for a in anomalies if a.get('severity') == 'high']
        medium_severity = [a for a in anomalies if a.get('severity') == 'medium']

        if high_severity:
            st.markdown("### 🔴 High Severity")
            st.markdown('<div class="chart-helper">Z-score &gt; 3.0 — significant deviation from historical norms.</div>', unsafe_allow_html=True)
            for a in high_severity:
                cohort_info = f" in {a.get('dimension', 'overall')}: **{a.get('cohort', 'all')}**" if 'cohort' in a else ""
                st.markdown(f"""
                <div class="anomaly-high">
                    <strong>{a['metric'].replace('_', ' ').title()}</strong>{cohort_info}<br>
                    Current: <strong>{a['current_value']:.1%}</strong> &nbsp;|&nbsp; Historical avg: {a['historical_mean']:.1%}<br>
                    Z-score: {a['z_score']} ({a['direction']})
                </div>
                """, unsafe_allow_html=True)

        if medium_severity:
            st.markdown("### 🟡 Medium Severity")
            st.markdown('<div class="chart-helper">Z-score 2.0–3.0 — notable deviation worth monitoring.</div>', unsafe_allow_html=True)
            for a in medium_severity[:10]:
                cohort_info = f" in {a.get('dimension', 'overall')}: **{a.get('cohort', 'all')}**" if 'cohort' in a else ""
                st.markdown(f"""
                <div class="anomaly-medium">
                    <strong>{a['metric'].replace('_', ' ').title()}</strong>{cohort_info}<br>
                    Current: <strong>{a['current_value']:.1%}</strong> &nbsp;|&nbsp; Historical avg: {a['historical_mean']:.1%}<br>
                    Z-score: {a['z_score']} ({a['direction']})
                </div>
                """, unsafe_allow_html=True)

    st.divider()

    # Weekly trends
    st.markdown("### Weekly Trends")
    st.markdown('<div class="chart-helper">📊 Success rate over time (line) with decision volume (bars). Use to identify trend changes.</div>', unsafe_allow_html=True)

    weekly = engine.get_weekly_trends()

    if len(weekly) > 0:
        fig = make_subplots(specs=[[{"secondary_y": True}]])

        fig.add_trace(
            go.Scatter(
                x=weekly['week_start'],
                y=weekly['success_rate'],
                mode='lines+markers',
                name='Success Rate',
                line=dict(color='#6366f1', width=2),
                marker=dict(size=8)
            ),
            secondary_y=False
        )

        fig.add_trace(
            go.Bar(
                x=weekly['week_start'],
                y=weekly['volume'],
                name='Decision Volume',
                opacity=0.3,
                marker_color='#94a3b8'
            ),
            secondary_y=True
        )

        fig.update_layout(
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(color='#111827')
        )
        fig.update_yaxes(title_text="Success Rate", secondary_y=False, showgrid=True, gridcolor='#e5e7eb')
        fig.update_yaxes(title_text="Volume", secondary_y=True, showgrid=False)
        fig.update_xaxes(title_text="Week", showgrid=False)

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Insufficient data for weekly trends.")


def render_insights(engine: AnalyticsEngine, time_window: int):
    """Render AI-generated insights with Phase 2 capabilities."""

    # Section intro
    st.markdown('<div class="section-header">Insights & Patterns</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">AI-assisted pattern discovery and narrative synthesis. All insights cite source metrics and use correlation language (not causal claims).</div>', unsafe_allow_html=True)

    use_ai = st.toggle("Enable AI Analysis (Phase 2)", value=True,
                      help="Uses pattern clustering and narrative synthesis")

    scoreboard = engine.compute_scoreboard(time_window)
    metrics_df = engine.aggregate_metrics(['game_id'], time_window)
    weekly_trends = engine.get_weekly_trends()
    anomalies = engine.detect_anomalies()

    if use_ai:
        ai_engine = AIInsightsEngine(use_llm=False)
        ai_results = ai_engine.analyze(metrics_df, scoreboard, weekly_trends)

        # Narrative Summary
        st.markdown("### Executive Summary")
        narrative = ai_results['narrative']

        st.markdown(f"""
        <div class="insight-box">
            {narrative['summary']}
            <br><br>
            <small><strong>Confidence:</strong> {narrative['confidence']}</small>
        </div>
        """, unsafe_allow_html=True)

        # Key Findings
        if narrative['key_findings']:
            st.markdown("### Key Findings")
            for i, finding in enumerate(narrative['key_findings'], 1):
                st.markdown(f"{i}. {finding}")

        # Pattern Discovery
        if ai_results['patterns']:
            st.markdown("### Discovered Patterns")
            st.markdown('<div class="chart-helper">Patterns identified via clustering on aggregated metrics. Confidence reflects sample size.</div>', unsafe_allow_html=True)

            for pattern in ai_results['patterns']:
                confidence_color = {'high': '#22c55e', 'medium': '#d97706', 'low': '#dc2626'}
                border_color = confidence_color.get(pattern['confidence'], '#6b7280')

                st.markdown(f"""
                <div class="pattern-card" style="border-left-color: {border_color};">
                    <strong>{pattern['type'].replace('_', ' ').title()}</strong>
                    <span style="color: {border_color};">({pattern['confidence']} confidence)</span><br>
                    {pattern['description']}<br>
                    <small>Cohorts: {', '.join(pattern['cohorts'][:5])}{'...' if len(pattern['cohorts']) > 5 else ''}</small>
                </div>
                """, unsafe_allow_html=True)

        # Metric Citations
        with st.expander("📎 View Metric Citations"):
            st.markdown("All insights are grounded in these computed metrics:")
            for citation in narrative['citations']:
                st.code(citation, language=None)

    else:
        st.info("AI Analysis disabled. Showing deterministic insights only.")

        insights = []

        by_dt = pd.DataFrame(scoreboard.get('by_decision_type', []))
        if len(by_dt) > 0 and 'is_reliable' in by_dt.columns:
            reliable_dt = by_dt[by_dt['is_reliable']]
            if len(reliable_dt) > 0:
                best_dt = reliable_dt.loc[reliable_dt['success_rate'].idxmax()]
                worst_dt = reliable_dt.loc[reliable_dt['success_rate'].idxmin()]
                insights.append({
                    'title': 'Decision Type Performance',
                    'text': f"<strong>{best_dt['decision_type']}</strong> shows the highest success rate at "
                           f"{best_dt['success_rate']:.1%} ({best_dt['decision_volume']:,} decisions). "
                           f"<strong>{worst_dt['decision_type']}</strong> has the lowest at {worst_dt['success_rate']:.1%}.",
                    'refs': f"success_rate[{best_dt['decision_type']}]={best_dt['success_rate']:.3f}"
                })

        by_lc = pd.DataFrame(scoreboard.get('by_lifecycle', []))
        if len(by_lc) > 0 and 'is_reliable' in by_lc.columns:
            reliable_lc = by_lc[by_lc['is_reliable']]
            if len(reliable_lc) > 0:
                best_lc = reliable_lc.loc[reliable_lc['success_rate'].idxmax()]
                insights.append({
                    'title': 'Lifecycle Effectiveness',
                    'text': f"Decisions targeting <strong>{best_lc['lifecycle_stage']}</strong> players show the "
                           f"highest success rate ({best_lc['success_rate']:.1%}).",
                    'refs': f"success_rate[{best_lc['lifecycle_stage']}]={best_lc['success_rate']:.3f}"
                })

        if len(anomalies) > 0:
            high_anomalies = [a for a in anomalies if a.get('severity') == 'high']
            if high_anomalies:
                a = high_anomalies[0]
                insights.append({
                    'title': 'Anomaly Alert',
                    'text': f"Significant {a['direction']} detected in <strong>{a['metric']}</strong> "
                           f"(current: {a['current_value']:.1%}, historical avg: {a['historical_mean']:.1%}).",
                    'refs': f"{a['metric']}_zscore={a['z_score']}"
                })

        for insight in insights:
            st.markdown(f"""
            <div class="insight-box">
                <strong>{insight['title']}</strong><br>
                {insight['text']}<br>
                <small>Ref: {insight['refs']}</small>
            </div>
            """, unsafe_allow_html=True)

        if not insights:
            st.info("No significant patterns detected with current filters.")


def render_export(engine: AnalyticsEngine, time_window: int):
    """Render export functionality."""

    # Section intro
    st.markdown('<div class="section-header">Export Data</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-description">Download aggregated metrics and insights as CSV or Markdown for offline analysis or reporting.</div>', unsafe_allow_html=True)

    export_type = st.selectbox(
        "Select export type",
        ["Scoreboard Summary", "Decision Type Metrics", "Lifecycle Metrics", "Cohort Comparison", "Anomalies"],
        help="Choose which data to export"
    )

    if export_type == "Scoreboard Summary":
        scoreboard = engine.compute_scoreboard(time_window)
        export_data = pd.DataFrame([scoreboard['overall']])
    elif export_type == "Decision Type Metrics":
        export_data = engine.aggregate_metrics(['decision_type'], time_window)
    elif export_type == "Lifecycle Metrics":
        export_data = engine.aggregate_metrics(['lifecycle_stage'], time_window)
    elif export_type == "Cohort Comparison":
        export_data = engine.aggregate_metrics(['game_id', 'lifecycle_stage', 'decision_type'], time_window)
    else:
        anomalies = engine.detect_anomalies()
        export_data = pd.DataFrame(anomalies) if anomalies else pd.DataFrame()

    if len(export_data) > 0:
        st.dataframe(export_data, use_container_width=True)

        col1, col2 = st.columns(2)

        with col1:
            csv = export_data.to_csv(index=False)
            st.download_button(
                "📥 Download CSV",
                csv,
                file_name=f"blindspot2_{export_type.lower().replace(' ', '_')}.csv",
                mime="text/csv"
            )

        with col2:
            md = f"# Blind Spot 2 Export: {export_type}\n\n"
            md += f"Time Window: Last {time_window} days\n\n"
            md += export_data.to_markdown(index=False)

            st.download_button(
                "📥 Download Markdown",
                md,
                file_name=f"blindspot2_{export_type.lower().replace(' ', '_')}.md",
                mime="text/markdown"
            )
    else:
        st.info("No data available for export with current filters.")


def main():
    """Main application entry point."""

    # Header
    st.markdown('<div class="main-header">Blind Spot 2</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Insight & Understanding Layer — What is working, for whom, and why?</div>', unsafe_allow_html=True)

    # Load data
    df = load_data()

    if df is None:
        st.error("❌ No data found. Please run the data generator first:")
        st.code("cd blindspot2 && python -m data_gen.generator")
        return

    # Start with full dataset
    filtered_df = df.copy()

    # Sidebar filters
    st.sidebar.markdown("## Filters")

    time_window = st.sidebar.selectbox(
        "Time Window",
        [7, 30, 90, None],
        index=2,
        format_func=lambda x: f"Last {x} days" if x else "All time"
    )

    games = ['All'] + sorted(df['game_id'].unique().tolist())
    selected_game = st.sidebar.selectbox("Game", games)
    if selected_game != 'All':
        filtered_df = filtered_df[filtered_df['game_id'] == selected_game]
    else:
        selected_game = df['game_id'].iloc[0]

    genres = ['All'] + sorted(df['genre'].unique().tolist())
    selected_genre = st.sidebar.selectbox("Genre", genres)
    if selected_genre != 'All':
        filtered_df = filtered_df[filtered_df['genre'] == selected_genre]

    lifecycles = ['All'] + sorted(df['lifecycle_stage'].unique().tolist())
    selected_lifecycle = st.sidebar.selectbox("Lifecycle Stage", lifecycles)
    if selected_lifecycle != 'All':
        filtered_df = filtered_df[filtered_df['lifecycle_stage'] == selected_lifecycle]

    decision_types = ['All'] + sorted(df['decision_type'].unique().tolist())
    selected_dt = st.sidebar.selectbox("Decision Type", decision_types)
    if selected_dt != 'All':
        filtered_df = filtered_df[filtered_df['decision_type'] == selected_dt]

    # Create engine with filtered data
    engine = AnalyticsEngine(filtered_df)

    # Sidebar info
    st.sidebar.divider()
    st.sidebar.markdown(f"**Records**: {len(filtered_df):,}")
    st.sidebar.markdown(f"**Min sample**: {MIN_SAMPLE_SIZE}")

    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Scoreboard",
        "🔄 Comparisons",
        "⚠️ Anomalies",
        "💡 Insights",
        "📥 Export"
    ])

    with tab1:
        render_scoreboard(engine, time_window)

    with tab2:
        render_comparisons(engine, time_window, selected_game)

    with tab3:
        render_anomalies(engine)

    with tab4:
        render_insights(engine, time_window)

    with tab5:
        render_export(engine, time_window)


if __name__ == "__main__":
    main()
