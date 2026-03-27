# DEPLOY.md
## Render.com Free Deployment

---

## requirements.txt

```
requests==2.31.0
pandas==2.2.0
yfinance==0.2.36
plotly==5.19.0
dash==2.16.1
dash-bootstrap-components==1.5.0
transformers==4.38.0
torch==2.2.0
statsmodels==0.14.1
scipy==1.12.0
python-dotenv==1.0.1
loguru==0.7.2
gunicorn==21.2.0
```

---

## deploy/render.yaml

```yaml
services:
  - type: web
    name: one-man-economy
    env: python
    buildCommand: pip install -r requirements.txt
    startCommand: gunicorn dashboard.app:server --bind 0.0.0.0:$PORT --workers 1
    envVars:
      - key: EIA_API_KEY
        sync: false
      - key: SCRAPECREATORS_API_KEY
        sync: false
      - key: PYTHON_VERSION
        value: 3.11.0
    disk:
      name: data
      mountPath: /data
      sizeGB: 1
```

---

## Step-by-Step Deployment

```bash
# 1. Push to GitHub
git init
git add .
git commit -m "Initial commit — One Man Economy dashboard"
git remote add origin https://github.com/rasinmuhammed/one-man-economy
git push -u origin main

# 2. Go to render.com
# - Sign up free with GitHub
# - New > Web Service
# - Connect your repo
# - Build command: pip install -r requirements.txt
# - Start command: gunicorn dashboard.app:server --bind 0.0.0.0:$PORT --workers 1
# - Add environment variables: EIA_API_KEY and SCRAPECREATORS_API_KEY
# - Deploy

# 3. Your URL:
# https://one-man-economy.onrender.com
```

---

## .env.example

```
EIA_API_KEY=get_free_key_at_eia.gov_opendata
SCRAPECREATORS_API_KEY=get_free_key_at_scrapecreators.com
DATABASE_URL=sqlite:///data/markets.db
```

---

# WEEKPLAN.md
## 4 Weekends — Exact Build Order

---

## Weekend 1 — Data Pipeline
**Goal: All four data streams flowing into SQLite**

```
Saturday AM (2hrs):
  - mkdir one-man-economy && cd one-man-economy
  - pip install -r requirements.txt
  - Register EIA API key at eia.gov/opendata (2 mins, instant)
  - Register ScrapeCreators free key at scrapecreators.com
  - python collect/init_db.py

Saturday PM (2hrs):
  - python collect/market_data.py → verify 5 years of S&P 500 prints
  - python collect/oil_prices.py → verify WTI prices print
  - python collect/trump_posts.py → verify posts fetch

Sunday AM (2hrs):
  - Download Trump archive CSV from thetrumparchive.com
  - Load into DB with load_historical_posts_from_csv()
  - Verify: sqlite3 data/markets.db "SELECT COUNT(*) FROM posts"

Sunday PM (1hr):
  - Verify all tables have data
  - Commit to GitHub
```

**Weekend 1 deliverable:** `python collect/init_db.py && python collect/market_data.py` prints data. DB has all four streams.

---

## Weekend 2 — Analysis Engine
**Goal: Every post has sentiment score, topic label, and market impact**

```
Saturday AM:
  - python analyse/sentiment.py
  - This runs FinBERT over all posts — let it run (~2hrs on CPU for 5000 posts)
  - Start it, go do something else

Saturday PM:
  - python analyse/topics.py
  - Zero-shot classification — runs faster than FinBERT (~30min for 5000 posts)

Sunday AM:
  - python analyse/correlations.py
  - Check the output: Pearson r, Granger p-value, % moves preceded
  - THIS IS YOUR HEADLINE FINDING — screenshot it

Sunday PM:
  - If Granger p < 0.05: "Trump post sentiment is a statistically significant
    predictor of S&P 500 movement" — this is publishable
  - Commit to GitHub
```

**Weekend 2 deliverable:** CSV of all posts with sentiment + topics + market impact. The core finding exists.

---

## Weekend 3 — Dashboard
**Goal: Live URL at onrender.com**

```
Saturday AM:
  - python dashboard/app.py → verify runs at localhost:8050
  - Main chart renders with posts overlaid on S&P 500 + oil

Saturday PM:
  - Add topic heatmap
  - Add sentiment timeline
  - Add live feed section

Sunday AM:
  - Push to GitHub
  - Deploy to Render.com (follow DEPLOY.md steps)
  - Verify live URL works

Sunday PM:
  - Share URL with one trusted person for feedback
  - Fix any obvious issues
```

**Weekend 3 deliverable:** Live URL. Send it to anyone.

---

## Weekend 4 — Content
**Goal: Article + reel + LinkedIn post all published**

```
Saturday AM:
  - Write Medium article:
    "I built a dashboard tracking how one man moves global markets.
     Here's what I found."
  - Include: your actual Granger p-value, Pearson r, % moves preceded
  - Include: the $580M March 24 moment as anchor
  - Include: link to live dashboard

Saturday PM:
  - Record Instagram reel (60 seconds, phone camera, Maono mic):
    "I spent 4 weekends building this. One man's posts move $580M
     in 15 minutes. Here's the data." Show dashboard on screen.

Sunday:
  - Publish Medium article → submit to Towards AI
  - Post LinkedIn (Post 5 from Razinology content plan)
  - Post Instagram reel as @razinology
  - Post GitHub link on HackerNews Show HN
```

**Weekend 4 deliverable:** Live dashboard + published article + LinkedIn post + Instagram reel.

---

## Quick Reference — All Commands

```bash
# Initial setup
python collect/init_db.py

# Collect all data
python collect/market_data.py
python collect/oil_prices.py
python collect/trump_posts.py

# Run analysis (start Saturday morning, let run)
python analyse/sentiment.py
python analyse/topics.py
python analyse/correlations.py

# Run dashboard locally
python dashboard/app.py
# Open http://localhost:8050

# Deploy
git push origin main
# Then deploy via Render.com dashboard
```

---

## The One Command That Verifies Everything Works

```bash
python -c "
import yfinance as yf
import requests
import sqlite3

# Test 1: yfinance
df = yf.download('^GSPC', period='5d', progress=False)
print(f'yfinance: OK — {len(df)} days of S&P 500 data')

# Test 2: SQLite
conn = sqlite3.connect('data/markets.db')
tables = conn.execute(\"SELECT name FROM sqlite_master WHERE type='table'\").fetchall()
conn.close()
print(f'SQLite: OK — tables: {[t[0] for t in tables]}')

print('Setup verified. Start building.')
"
```
