# One Man. $580M. 15 Minutes.
## Trump-Markets-Geopolitics Intelligence Dashboard
### Razinology Project #001

**Project name:** The One-Man Economy  
**GitHub repo:** `github.com/rasinmuhammed/one-man-economy`  
**Deadline:** 4 weekends. Live by April 20 2026.  
**Total cost:** ₹0  
**Author:** Muhammed Rasin O M

---

## What This Builds

A live, real-time dashboard that tracks how Trump's Truth Social posts correlate with and predict global market movements — specifically WTI crude oil prices and the S&P 500.

On March 24 2026, traders placed $580 million in oil bets exactly 15 minutes before Trump posted about Iran talks. This dashboard makes that pattern visible to everyone, in real time.

---

## Project Structure

```
one-man-economy/
├── README.md
├── ARCHITECTURE.md
├── requirements.txt
├── .env.example
├── collect/
│   ├── trump_posts.py
│   ├── oil_prices.py
│   └── market_data.py
├── analyse/
│   ├── sentiment.py
│   ├── topics.py
│   └── correlations.py
├── dashboard/
│   ├── app.py
│   ├── charts.py
│   └── layout.py
├── data/
│   └── .gitkeep
└── deploy/
    └── render.yaml
```

---

## Documents for AI Agent

| File | Purpose |
|------|---------|
| `ARCHITECTURE.md` | Full system design — read this first |
| `DATA_PIPELINE.md` | All four data streams with complete code |
| `ANALYSIS_ENGINE.md` | FinBERT sentiment, topic classification, Granger causality |
| `DASHBOARD.md` | Plotly Dash build instructions |
| `DEPLOY.md` | Render.com free deployment |
| `WEEKPLAN.md` | Weekend-by-weekend build order |

---

## Tech Stack Summary

| Layer | Library | Why |
|-------|---------|-----|
| Trump posts | ScrapeCreators API + requests | Free tier, handles anti-bot |
| Oil prices | EIA API + requests | Official US govt data, free, unlimited |
| Stock market | yfinance | No key needed, Yahoo Finance wrapper |
| Sentiment | ProsusAI/finbert (HuggingFace) | Finance-tuned BERT, not VADER |
| Topic classification | facebook/bart-large-mnli | Zero-shot, no training needed |
| Correlation | statsmodels (Granger), scipy (Pearson) | Academic-grade statistical tests |
| Dashboard | Plotly Dash + dash-bootstrap-components | Real product look, not notebook look |
| Storage | SQLite (local) → PostgreSQL (prod) | Simple, free, sufficient |
| Hosting | Render.com free tier | Free, persistent, auto-deploys from GitHub |

---

## Install Everything

```bash
pip install requests pandas yfinance plotly dash dash-bootstrap-components \
    transformers torch statsmodels scipy sqlite-utils python-dotenv \
    schedule loguru
```

---

## Environment Variables

```bash
# .env file
EIA_API_KEY=your_key_from_eia.gov
SCRAPECREATORS_API_KEY=your_free_key
DATABASE_URL=sqlite:///data/markets.db
```

---

## Verify Setup Works

```bash
python -c "import yfinance as yf; print(yf.download('^GSPC', period='5d')['Close'])"
```

If five closing prices print — you are ready to build.
