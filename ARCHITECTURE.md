# ARCHITECTURE.md
## System Design — Read This First

---

## The Four Data Streams

```
Stream 1: Trump Posts (Truth Social)
    → Real-time + historical posts from @realDonaldTrump
    → Timestamped, topic-classified, sentiment-scored

Stream 2: WTI + Brent Crude Oil Prices
    → Daily spot prices from EIA API
    → Free, official US government data, goes back to 1986

Stream 3: Stock Market (S&P 500, Dow, Nasdaq, VIX)
    → Daily + intraday prices via yfinance
    → Free, no API key needed

Stream 4: Geopolitical Event Tags
    → Auto-classified via zero-shot NLI model
    → Categories: Iran, China, Russia, Tariffs, Fed, OPEC, Domestic
```

---

## The Three Analysis Layers

```
Layer 1 — Sentiment Scoring
    Input:  Raw Trump post text
    Model:  ProsusAI/finbert (finance-tuned BERT)
    Output: label (positive/negative/neutral) + compound score (-1 to +1)
    Why not VADER: VADER misses financial framing. FinBERT is trained
                   on earnings calls and financial news. It understands
                   "tremendous deal" vs "disaster for energy markets."

Layer 2 — Correlation Engine
    Input:  Post timestamp + sentiment score
    Method: For each post, measure market % change in 15min, 1hr, 6hr, 24hr windows
    Stats:  Pearson correlation + Granger causality test (p-value)
    Output: "Post sentiment is a statistically significant predictor
             of market movement within 24 hours (p=0.03)"

Layer 3 — Topic Classification
    Input:  Raw post text
    Model:  facebook/bart-large-mnli (zero-shot NLI)
    Labels: ['Iran nuclear deal', 'China trade war', 'Russia Ukraine',
             'Federal Reserve', 'OPEC oil', 'Middle East conflict', 'Domestic policy']
    Output: primary_topic + confidence score
```

---

## Data Flow Diagram

```
Truth Social API
      │
      ▼
fetch_trump_posts()
      │
      ├──► FinBERT sentiment_score → posts.sentiment_compound
      │
      └──► BART zero-shot → posts.primary_topic
                │
                ▼
         SQLite Database
         ┌─────────────────────────────────┐
         │ posts        oil_prices          │
         │ ──────────   ─────────────       │
         │ id           date                │
         │ text         wti_price           │
         │ timestamp    brent_price         │
         │ sentiment                        │
         │ topic        market_data         │
         │ likes        ──────────────      │
         │ reposts      date                │
         │              sp500_close         │
         │              dow_close           │
         │              nasdaq_close        │
         │              vix_close           │
         └─────────────────────────────────┘
                │
                ▼
         correlations.py
         ┌──────────────────────────────────┐
         │ For each post:                   │
         │   - market impact at 1h/6h/24h   │
         │   - Granger causality p-value    │
         │   - Pearson correlation r        │
         └──────────────────────────────────┘
                │
                ▼
         Plotly Dash Dashboard
         ┌──────────────────────────────────┐
         │ Hero: "One Man. $580M. 15 Min."  │
         │ 4 metric cards                   │
         │ Dual-axis time series chart      │
         │ Topic heatmap                    │
         │ Live feed (refreshes 5 min)      │
         │ $580M moment callout             │
         └──────────────────────────────────┘
                │
                ▼
         Render.com (free hosting)
         rasin-trump-markets.onrender.com
```

---

## Database Schema

```sql
CREATE TABLE posts (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    timestamp DATETIME NOT NULL,
    likes INTEGER DEFAULT 0,
    reposts INTEGER DEFAULT 0,
    sentiment_label TEXT,         -- 'positive', 'negative', 'neutral'
    sentiment_score REAL,         -- confidence 0-1
    sentiment_compound REAL,      -- -1 to +1
    primary_topic TEXT,
    topic_confidence REAL,
    sp500_1h_change REAL,
    sp500_6h_change REAL,
    sp500_24h_change REAL,
    oil_1h_change REAL,
    oil_6h_change REAL,
    oil_24h_change REAL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE oil_prices (
    date DATE PRIMARY KEY,
    wti_price REAL,
    brent_price REAL
);

CREATE TABLE market_data (
    date DATE PRIMARY KEY,
    sp500_close REAL,
    sp500_volume INTEGER,
    dow_close REAL,
    nasdaq_close REAL,
    vix_close REAL
);

CREATE TABLE correlations (
    computed_at DATETIME PRIMARY KEY,
    pearson_r REAL,
    granger_p_value REAL,
    granger_significant BOOLEAN,
    posts_analysed INTEGER,
    major_moves_preceded INTEGER,
    pct_moves_preceded REAL
);
```

---

## Key Design Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Sentiment model | FinBERT not VADER | Finance-domain training |
| Causality test | Granger not just Pearson | Predicts, not just correlates |
| Topic classification | Zero-shot not trained classifier | No labelled data needed |
| Dashboard framework | Dash not Streamlit | Looks like a product not a notebook |
| Database | SQLite → PostgreSQL | Simple local dev, scalable prod |
| Hosting | Render.com | Free tier with persistent storage |

---

## What Makes This Unique vs Everything Online

1. **FinBERT not VADER** — every academic paper uses VADER. You don't.
2. **Granger causality not just correlation** — statistically defensible finding
3. **Live dashboard not static notebook** — shareable URL anyone can open
4. **$580M anchor event** — most dramatic documented example, happened March 24 2026
5. **Cross-domain** — NLP + financial time series + geopolitical classification combined
6. **Built in public** — every weekend documented on LinkedIn = personal brand
