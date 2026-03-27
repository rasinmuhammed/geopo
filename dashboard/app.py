import dash
import dash_bootstrap_components as dbc
from dash import callback, Input, Output, html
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
