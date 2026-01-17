# Blind Spot 2

**Insight & Understanding Layer for Game Monetization Analytics**

Blind Spot 2 answers: *"What is working, for whom, and why?"* across decisions and outcomes.

## What is Blind Spot 2?

Blind Spot 2 is an analytics + insight system that sits above decision engines. It does **NOT** execute actions, target players, or change rules. Instead, it provides:

- **Aggregated metrics** by game, genre, lifecycle stage, decision type, and time window
- **Baseline comparisons** against peer groups and historical periods
- **Anomaly detection** for sudden changes in key metrics
- **Pattern discovery** using clustering
- **Narrative synthesis** with grounded, cited insights

## Deterministic-First Philosophy

This project follows a **deterministic-first** approach:

1. **Phase 1 (Deterministic Foundation)**: All core analytics are computed using reproducible, auditable methods with proper guardrails (minimum sample sizes, confidence intervals).

2. **Phase 2 (AI Layer)**: Pattern discovery and narrative synthesis are built *on top* of the deterministic foundation. AI is fed only aggregated metrics, never raw sensitive data.

This ensures:
- Results are reproducible and explainable
- Uncertainty is quantified (confidence intervals)
- AI insights cite their source metrics
- No hallucinated numbers or causal claims

## Features

### Scoreboard
- Total decisions, success rate, retention metrics
- Breakdown by decision type, lifecycle stage, genre
- Top/bottom performers by cohort
- Confidence intervals on all rates

### Cohort Comparisons
- Peer group comparison (same genre)
- Historical baseline (week-over-week)
- Delta analysis with reliability indicators

### Anomaly Detection
- Z-score based detection with configurable threshold
- Cohort-level anomaly flagging
- Weekly trend visualization

### AI Insights (Phase 2)
- Pattern discovery via clustering
- Executive narrative synthesis
- All insights cite computed metrics
- Cautious language ("correlates with", "appears to")

## Project Structure

```
blindspot2/
├── data_gen/           # Synthetic data generation
│   └── generator.py    # Multi-game dataset generator
├── analytics/          # Deterministic analytics engine
│   └── engine.py       # Aggregations, baselines, guardrails
├── ai/                 # AI insights module
│   └── insights.py     # Pattern discovery, narrative synthesis
├── app/                # Streamlit application
│   └── main.py         # Dashboard UI
├── tests/              # QA tests
│   ├── test_analytics.py
│   ├── test_ai.py
│   └── test_data_gen.py
├── data/               # Generated data (CSV files)
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Create virtual environment and install dependencies

```bash
cd blindspot2
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Generate synthetic data

```bash
python -m data_gen.generator
```

This creates `data/players.csv` and `data/decisions.csv` with 10,000 players and ~25,000 decisions over 90 days.

### 3. Run the analytics engine (optional CLI check)

```bash
python -m analytics.engine
```

### 4. Launch the Streamlit app

```bash
streamlit run app/main.py
```

Open http://localhost:8501 in your browser.

### 5. Run tests

```bash
pytest tests/ -v
```

## Extending with Real Data

To use real data instead of synthetic:

1. **Prepare your data** in the same format as `data/decisions.csv`:
   - Required columns: `player_id`, `game_id`, `decision_type`, `timestamp`, `success`, `active_7d`, `active_30d`
   - Optional columns: `genre`, `platform`, `lifecycle_stage`, `region`, `success_probability`

2. **Place the file** at `data/decisions.csv` (or modify the path in `app/main.py`)

3. **Remove forbidden columns** before loading:
   - Never include: ZIP/postal codes, age/birthday, demographic inference data

4. **Update the Streamlit app** if you have different games/genres/lifecycles

## Constraints & Guardrails

### Minimum Sample Size
Results are flagged as unreliable if `n < 30` (configurable in `analytics/engine.py`)

### Confidence Intervals
All rate metrics include 95% Wilson score intervals

### No Sensitive Features
The system never uses: ZIP codes, postal codes, age, birthday, gender, ethnicity, or any demographic inference

### Insight-Only
This system suggests interpretations but cannot trigger any actions

## Configuration

### Environment Variables (optional)

For AI narrative synthesis with LLM:
```bash
export OPENAI_API_KEY="your-key-here"
```

Then in `app/main.py`, change:
```python
ai_engine = AIInsightsEngine(use_llm=True)
```

### Adjustable Parameters

In `analytics/engine.py`:
- `MIN_SAMPLE_SIZE = 30` - Minimum n for reliable metrics
- `CONFIDENCE_LEVEL = 0.95` - Confidence interval level

In `ai/insights.py`:
- `min_cluster_size = 3` - Minimum cohorts per cluster
- `sensitivity = 2.0` - Z-score threshold for anomalies

## Data Model

### Decisions Table
| Column | Description |
|--------|-------------|
| decision_id | Unique decision identifier |
| player_id | Player identifier |
| game_id | Game identifier |
| genre | Game genre (RPG, Casual, etc.) |
| platform | Platform (mobile, PC, console) |
| region | Coarse region (NA, EU, APAC, LATAM) |
| lifecycle_stage | Player lifecycle (new, active, at_risk, dormant, reactivated) |
| decision_type | Type of decision (discount, winback, premium_offer, no_action) |
| matched_rule | Rule that triggered the decision |
| timestamp | When the decision was made |
| success_probability | Predicted success probability |
| success | Whether the decision succeeded (boolean) |
| active_7d | Player active within 7 days (boolean) |
| active_30d | Player active within 30 days (boolean) |

## Key Insight: Discount Trade-off

The synthetic data models a realistic pattern: **discounts boost short-term success but may hurt long-term retention** in certain cohorts (active/new players). This demonstrates the kind of nuanced insight Blind Spot 2 is designed to surface.

## License

Internal use only. Do not distribute.
