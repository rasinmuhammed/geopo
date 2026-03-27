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
