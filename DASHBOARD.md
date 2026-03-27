# DASHBOARD.md
## Plotly Dash Dashboard — Complete Code

---

## Why Dash Not Streamlit

Streamlit looks like a data science notebook. Dash looks like a real product.
For something shown to PMs, VCs, and hiring managers — that difference matters.
Dash also supports real-time callbacks and auto-refresh natively.

---

## dashboard/charts.py

```python
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import sqlite3

DB_PATH = "data/markets.db"


def load_chart_data():
    """Load all data needed for charts from SQLite."""
    conn = sqlite3.connect(DB_PATH)

    posts = pd.read_sql("""
        SELECT id, text, timestamp, sentiment_compound, sentiment_label,
               primary_topic, likes, reposts,
               sp500_24h_change, oil_24h_change
        FROM posts
        WHERE sentiment_compound IS NOT NULL
        ORDER BY timestamp ASC
    """, conn)

    market = pd.read_sql(
        "SELECT date, sp500_close, vix_close FROM market_data ORDER BY date", conn
    )

    oil = pd.read_sql(
        "SELECT date, wti_price FROM oil_prices ORDER BY date", conn
    )

    stats = pd.read_sql(
        "SELECT * FROM correlations ORDER BY computed_at DESC LIMIT 1", conn
    )

    conn.close()

    posts["timestamp"] = pd.to_datetime(posts["timestamp"])
    market["date"] = pd.to_datetime(market["date"])
    oil["date"] = pd.to_datetime(oil["date"])

    return posts, market, oil, stats


def build_main_chart(posts, market, oil):
    """
    Dual-axis time series:
    - Left Y: S&P 500 closing price (grey line)
    - Right Y: WTI crude oil price (amber line)
    - Overlaid: Trump post sentiment markers (green=positive, red=negative, grey=neutral)
    """
    fig = go.Figure()

    # S&P 500 line
    fig.add_trace(go.Scatter(
        x=market["date"],
        y=market["sp500_close"],
        name="S&P 500",
        line=dict(color="#94A3B8", width=1.5),
        yaxis="y1",
        hovertemplate="S&P 500: %{y:,.0f}<extra></extra>",
    ))

    # WTI Oil line
    fig.add_trace(go.Scatter(
        x=oil["date"],
        y=oil["wti_price"],
        name="WTI Crude ($/bbl)",
        line=dict(color="#F59E0B", width=1.5),
        yaxis="y2",
        hovertemplate="WTI: $%{y:.2f}<extra></extra>",
    ))

    # Trump post markers — coloured by sentiment
    for _, post in posts.iterrows():
        compound = post["sentiment_compound"]

        if compound > 0.15:
            color = "#22C55E"    # Green — positive
            symbol = "triangle-up"
        elif compound < -0.15:
            color = "#EF4444"    # Red — negative
            symbol = "triangle-down"
        else:
            color = "#94A3B8"    # Grey — neutral
            symbol = "circle"

        # Vertical line at post timestamp
        fig.add_vline(
            x=post["timestamp"],
            line_width=0.8,
            line_dash="dot",
            line_color=color,
            opacity=0.6,
        )

    # Scatter overlay for hover info on posts
    pos_posts = posts[posts["sentiment_compound"] > 0.15]
    neg_posts = posts[posts["sentiment_compound"] < -0.15]

    for subset, color, name in [
        (pos_posts, "#22C55E", "Positive Post"),
        (neg_posts, "#EF4444", "Negative Post"),
    ]:
        if not subset.empty:
            # Get approximate S&P 500 price at post date for y position
            merged = subset.merge(
                market.rename(columns={"date": "post_date", "sp500_close": "price"}),
                left_on=subset["timestamp"].dt.date.astype(str),
                right_on=market["date"].dt.date.astype(str),
                how="left",
            )

            fig.add_trace(go.Scatter(
                x=subset["timestamp"],
                y=[market["sp500_close"].mean()] * len(subset),
                mode="markers",
                marker=dict(color=color, size=8, symbol="circle"),
                name=name,
                yaxis="y1",
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Sentiment: %{customdata[1]:.2f}<br>"
                    "Topic: %{customdata[2]}<br>"
                    "Likes: %{customdata[3]:,}<extra></extra>"
                ),
                customdata=subset[["text", "sentiment_compound", "primary_topic", "likes"]].values,
            ))

    fig.update_layout(
        title={
            "text": "Trump Posts vs Global Markets — 2021 to Present",
            "font": {"size": 18, "color": "#F8FAFC"},
        },
        template="plotly_dark",
        plot_bgcolor="#0F172A",
        paper_bgcolor="#0F172A",
        hovermode="x unified",
        yaxis=dict(
            title="S&P 500",
            titlefont=dict(color="#94A3B8"),
            tickfont=dict(color="#94A3B8"),
            gridcolor="#1E293B",
        ),
        yaxis2=dict(
            title="WTI Oil ($/bbl)",
            titlefont=dict(color="#F59E0B"),
            tickfont=dict(color="#F59E0B"),
            overlaying="y",
            side="right",
            gridcolor="#1E293B",
        ),
        legend=dict(
            orientation="h",
            y=1.08,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94A3B8"),
        ),
        height=480,
        margin=dict(l=60, r=60, t=80, b=40),
    )

    return fig


def build_topic_heatmap(posts):
    """
    Heatmap: rows = geopolitical topics, columns = market (S&P vs Oil)
    Cell value = average market % change within 24h of posts on that topic
    Shows: which topics cause biggest market swings
    """
    if "sp500_24h_change" not in posts.columns or posts["sp500_24h_change"].isna().all():
        return go.Figure()  # Return empty if no impact data yet

    topic_impact = posts.groupby("primary_topic").agg(
        sp500_avg=("sp500_24h_change", "mean"),
        oil_avg=("oil_24h_change", "mean"),
        count=("id", "count"),
    ).reset_index()

    topic_impact = topic_impact[topic_impact["count"] >= 3]  # Min 3 posts per topic

    z = topic_impact[["sp500_avg", "oil_avg"]].values.T
    topics = [t[:25] for t in topic_impact["primary_topic"].tolist()]

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=topics,
        y=["S&P 500 24h change (%)", "WTI Oil 24h change (%)"],
        colorscale=[
            [0.0, "#7F1D1D"],   # Dark red — negative
            [0.5, "#1E293B"],   # Dark neutral
            [1.0, "#14532D"],   # Dark green — positive
        ],
        zmid=0,
        text=[[f"{v:.2f}%" for v in row] for row in z],
        texttemplate="%{text}",
        hovertemplate="Topic: %{x}<br>%{y}: %{z:.2f}%<extra></extra>",
    ))

    fig.update_layout(
        title={"text": "Which Topics Move Markets Most", "font": {"color": "#F8FAFC"}},
        template="plotly_dark",
        plot_bgcolor="#0F172A",
        paper_bgcolor="#0F172A",
        height=280,
        margin=dict(l=160, r=40, t=60, b=80),
        xaxis=dict(tickangle=-30, tickfont=dict(size=11, color="#94A3B8")),
    )

    return fig


def build_sentiment_timeline(posts):
    """
    7-day rolling average of Trump post sentiment compound score.
    Shows mood trends over time.
    """
    daily = posts.groupby(posts["timestamp"].dt.date).agg(
        avg_sentiment=("sentiment_compound", "mean"),
        post_count=("id", "count"),
    ).reset_index()

    daily["timestamp"] = pd.to_datetime(daily["timestamp"])
    daily["rolling_sentiment"] = daily["avg_sentiment"].rolling(7, min_periods=1).mean()

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=daily["timestamp"],
        y=daily["avg_sentiment"],
        name="Daily Sentiment",
        marker_color=[
            "#22C55E" if v > 0 else "#EF4444"
            for v in daily["avg_sentiment"]
        ],
        opacity=0.4,
    ))

    fig.add_trace(go.Scatter(
        x=daily["timestamp"],
        y=daily["rolling_sentiment"],
        name="7-Day Rolling Average",
        line=dict(color="#60A5FA", width=2),
    ))

    fig.update_layout(
        title={"text": "Trump Post Sentiment Over Time", "font": {"color": "#F8FAFC"}},
        template="plotly_dark",
        plot_bgcolor="#0F172A",
        paper_bgcolor="#0F172A",
        height=280,
        yaxis=dict(range=[-1, 1], gridcolor="#1E293B"),
        margin=dict(l=60, r=40, t=60, b=40),
    )

    return fig
```

---

## dashboard/layout.py

```python
from dash import html, dcc
import dash_bootstrap_components as dbc


def create_layout():
    return dbc.Container([

        # ── HEADER ────────────────────────────────────────────────
        dbc.Row([
            dbc.Col([
                html.H1(
                    "One Man. $580M. 15 Minutes.",
                    className="display-5 fw-bold text-white mb-1",
                ),
                html.P(
                    "How Trump's words move global markets — live data, real analysis.",
                    className="text-secondary lead",
                ),
                html.Small(
                    "Built by Muhammed Rasin O M · Razinology · Updated every 5 minutes",
                    className="text-muted",
                ),
            ])
        ], className="pt-4 pb-3"),

        # ── THE $580M CALLOUT ──────────────────────────────────────
        dbc.Row([
            dbc.Col(
                dbc.Alert([
                    html.Strong("📍 March 24, 2026: "),
                    "Traders placed $580M in oil bets exactly 15 minutes before Trump posted about Iran talks. "
                    "Oil fell. Equities rose. This dashboard tracks the pattern.",
                ], color="warning", className="py-2"),
            )
        ], className="mb-3"),

        # ── METRIC CARDS ──────────────────────────────────────────
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H3(id="metric-correlation", className="text-primary fw-bold mb-0"),
                    html.Small("Sentiment vs S&P 500 Correlation (Pearson r)", className="text-muted"),
                ])
            ], className="bg-dark border-secondary"), width=3),

            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H3(id="metric-moves-preceded", className="text-warning fw-bold mb-0"),
                    html.Small("Major moves preceded by Trump post (24h)", className="text-muted"),
                ])
            ], className="bg-dark border-secondary"), width=3),

            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H3(id="metric-granger", className="text-success fw-bold mb-0"),
                    html.Small("Granger Causality p-value", className="text-muted"),
                ])
            ], className="bg-dark border-secondary"), width=3),

            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H3(id="metric-posts", className="text-info fw-bold mb-0"),
                    html.Small("Total posts analysed", className="text-muted"),
                ])
            ], className="bg-dark border-secondary"), width=3),
        ], className="mb-4"),

        # ── MAIN CHART ────────────────────────────────────────────
        dbc.Row([
            dbc.Col([
                dcc.Graph(id="main-chart", config={"displayModeBar": False}),
            ])
        ], className="mb-3"),

        # ── HEATMAP + SENTIMENT TIMELINE ─────────────────────────
        dbc.Row([
            dbc.Col(dcc.Graph(id="topic-heatmap", config={"displayModeBar": False}), width=7),
            dbc.Col(dcc.Graph(id="sentiment-timeline", config={"displayModeBar": False}), width=5),
        ], className="mb-3"),

        # ── LIVE FEED ─────────────────────────────────────────────
        dbc.Row([
            dbc.Col([
                html.H5("Latest Post Analysis", className="text-white mb-2"),
                html.Div(id="live-feed"),
            ])
        ], className="mb-4"),

        # ── AUTO REFRESH ──────────────────────────────────────────
        dcc.Interval(
            id="refresh-interval",
            interval=5 * 60 * 1000,   # Refresh every 5 minutes
            n_intervals=0,
        ),

        # ── FOOTER ────────────────────────────────────────────────
        dbc.Row([
            dbc.Col(
                html.Small([
                    "Data sources: Truth Social (ScrapeCreators), EIA API (oil prices), Yahoo Finance (markets). ",
                    "Sentiment: ProsusAI/FinBERT. Causality: Granger test (statsmodels). ",
                    html.A("GitHub", href="https://github.com/rasinmuhammed/one-man-economy",
                           className="text-primary"),
                    " · ",
                    html.A("Medium", href="https://medium.com/@rasinbinabdulla",
                           className="text-primary"),
                ], className="text-muted"),
            )
        ], className="border-top border-secondary pt-3 pb-4"),

    ], fluid=True, className="bg-dark min-vh-100")
```

---

## dashboard/app.py

```python
import dash
import dash_bootstrap_components as dbc
from dash import callback, Input, Output
from dashboard.layout import create_layout
from dashboard.charts import load_chart_data, build_main_chart, build_topic_heatmap, build_sentiment_timeline
import pandas as pd

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.SLATE],
    title="One Man Economy — Razinology",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)

server = app.server  # Expose Flask server for Render.com
app.layout = create_layout()


@callback(
    Output("main-chart", "figure"),
    Output("topic-heatmap", "figure"),
    Output("sentiment-timeline", "figure"),
    Output("metric-correlation", "children"),
    Output("metric-moves-preceded", "children"),
    Output("metric-granger", "children"),
    Output("metric-posts", "children"),
    Output("live-feed", "children"),
    Input("refresh-interval", "n_intervals"),
)
def update_all(n):
    posts, market, oil, stats = load_chart_data()

    main_fig = build_main_chart(posts, market, oil)
    heatmap_fig = build_topic_heatmap(posts)
    sentiment_fig = build_sentiment_timeline(posts)

    # Metric values
    if not stats.empty:
        r = stats["pearson_r"].iloc[0]
        correlation = f"r = {r:.3f}" if r else "Computing..."
        pct = stats["pct_moves_preceded"].iloc[0]
        moves = f"{pct:.0f}%" if pct else "Computing..."
        p = stats["granger_p_value"].iloc[0]
        granger = f"p = {p:.4f} ✓" if (p and p < 0.05) else (f"p = {p:.4f}" if p else "Computing...")
        n_posts = f"{int(stats['posts_analysed'].iloc[0]):,}" if stats["posts_analysed"].iloc[0] else "0"
    else:
        correlation = moves = granger = n_posts = "Loading..."

    # Live feed — latest 3 posts
    latest = posts.sort_values("timestamp", ascending=False).head(3)
    feed_items = []
    for _, post in latest.iterrows():
        compound = post["sentiment_compound"]
        color = "success" if compound > 0.15 else ("danger" if compound < -0.15 else "secondary")
        feed_items.append(
            dbc.Card([
                dbc.CardBody([
                    dbc.Badge(post["sentiment_label"].upper(), color=color, className="me-2"),
                    dbc.Badge(post["primary_topic"][:30], color="primary", className="me-2"),
                    html.Small(str(post["timestamp"])[:16], className="text-muted"),
                    html.P(str(post["text"])[:200] + "...", className="mt-2 mb-0 text-white small"),
                ])
            ], className="bg-dark border-secondary mb-2")
        )

    return (main_fig, heatmap_fig, sentiment_fig,
            correlation, moves, granger, n_posts, feed_items)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
```
