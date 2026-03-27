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

    # Trump post markers — Colored correctly by vectorized scatter trace in the next step
    # We skip adding 26,000 individual vertical lines because it freezes the browser.

    # Scatter overlay for hover info on posts (only strongly positive/negative to avoid clutter)
    pos_posts = posts[(posts["sentiment_compound"] >= 0.5)]
    neg_posts = posts[(posts["sentiment_compound"] <= -0.5)]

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
            merged["price"] = merged["price"].ffill().bfill()

            fig.add_trace(go.Scatter(
                x=merged["timestamp"],
                y=merged["price"],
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
            title_font=dict(color="#94A3B8"),
            tickfont=dict(color="#94A3B8"),
            gridcolor="#1E293B",
        ),
        yaxis2=dict(
            title="WTI Oil ($/bbl)",
            title_font=dict(color="#F59E0B"),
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
