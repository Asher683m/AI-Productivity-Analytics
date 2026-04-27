# =============================================================================
# AI Workplace Productivity — Interactive Analytics Dashboard
# Author: [Your Name] | Business Analytics Portfolio Project
# Run:  py dashboard.py   →   open http://127.0.0.1:8050
# Requires: pip install dash plotly pandas statsmodels
# =============================================================================

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, callback
import warnings
warnings.filterwarnings("ignore")

# ── Load & Prepare Data ───────────────────────────────────────────────────────
features = pd.read_csv("ai_productivity_features.csv")
targets  = pd.read_csv("ai_productivity_targets.csv")
df       = features.merge(targets, on="Employee_ID")

df["job_role"]                = df["job_role"].str.strip().str.title()
df["deadline_pressure_level"] = df["deadline_pressure_level"].str.strip().str.title()
df["burnout_risk_level"]      = df["burnout_risk_level"].str.strip().str.title()

PRESSURE_ORDER = ["Low", "Medium", "High"]
BURNOUT_ORDER  = ["Low", "Medium", "High"]
df["deadline_pressure_level"] = pd.Categorical(df["deadline_pressure_level"], categories=PRESSURE_ORDER, ordered=True)
df["burnout_risk_level"]      = pd.Categorical(df["burnout_risk_level"],      categories=BURNOUT_ORDER,  ordered=True)

def tier(s):
    if s >= 75: return "High Performer"
    elif s >= 50: return "Mid Performer"
    return "Low Performer"
df["productivity_tier"] = df["productivity_score"].apply(tier)

JOB_ROLES = sorted(df["job_role"].unique())
EXP_MIN   = int(df["experience_years"].min())
EXP_MAX   = int(df["experience_years"].max())

# ── Design System ─────────────────────────────────────────────────────────────
FONT = "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text', 'Helvetica Neue', Helvetica, Arial, sans-serif"

C = {
    "bg":      "#F5F5F7",
    "surface": "#FFFFFF",
    "border":  "#E0E0E5",
    "accent":  "#0071E3",
    "warn":    "#FF3B30",
    "ok":      "#30D158",
    "amber":   "#FF9F0A",
    "purple":  "#BF5AF2",
    "teal":    "#34AADC",
    "text":    "#1D1D1F",
    "muted":   "#6E6E73",
    "roles":   ["#0071E3","#30D158","#FF9F0A","#FF3B30","#BF5AF2","#34AADC"],
}

ROLE_COLOR_MAP = {role: C["roles"][i] for i, role in enumerate(JOB_ROLES)}

CHART_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor ="rgba(0,0,0,0)",
    font=dict(family=FONT, color=C["text"], size=11),
    margin=dict(l=48, r=24, t=56, b=40),
    title_font=dict(size=13, family=FONT, color=C["text"]),
    title_x=0,
    title_pad=dict(t=12, l=8),
    hoverlabel=dict(
        bgcolor=C["surface"], bordercolor=C["border"],
        font=dict(family=FONT, size=12, color=C["text"]),
    ),
)

# ── App ────────────────────────────────────────────────────────────────────────
app = Dash(__name__, title="AI Workplace Productivity")
app.config.suppress_callback_exceptions = True

# ── Component Helpers ─────────────────────────────────────────────────────────
def kpi_card(card_id, icon, title, value, subtitle, color):
    return html.Div([
        html.Div([
            html.Span(icon, style={"fontSize": "20px", "marginRight": "8px"}),
            html.Span(title, style={
                "fontSize": "11px", "fontWeight": "500", "color": C["muted"],
                "fontFamily": FONT, "textTransform": "uppercase", "letterSpacing": "0.4px",
            }),
        ], style={"display": "flex", "alignItems": "center", "marginBottom": "10px"}),
        html.Div(value, id=card_id, style={
            "fontSize": "30px", "fontWeight": "700", "color": color,
            "fontFamily": FONT, "letterSpacing": "-1px", "lineHeight": "1", "marginBottom": "6px",
        }),
        html.Div(subtitle, style={"fontSize": "11px", "color": C["muted"], "fontFamily": FONT}),
    ], style={
        "background": C["surface"], "borderRadius": "16px", "padding": "20px 22px",
        "flex": "1", "minWidth": "148px", "border": f"1px solid {C['border']}",
        "boxShadow": "0 2px 8px rgba(0,0,0,0.05)",
    })

def chart_card(graph_id, height=340):
    return html.Div([
        dcc.Graph(id=graph_id, config={"displayModeBar": False},
                  style={"height": f"{height}px"}),
    ], style={
        "flex": "1", "background": C["surface"], "borderRadius": "16px",
        "padding": "6px 6px 2px", "border": f"1px solid {C['border']}",
        "boxShadow": "0 2px 8px rgba(0,0,0,0.05)",
    })

def section_title(text):
    return html.Div([
        html.H2(text, style={
            "fontSize": "15px", "fontWeight": "600", "color": C["text"],
            "fontFamily": FONT, "margin": "0", "letterSpacing": "-0.2px",
        }),
        html.Div(style={"flex": "1", "height": "1px", "background": C["border"], "marginLeft": "14px"}),
    ], style={"display": "flex", "alignItems": "center", "margin": "28px 0 14px 0"})

def insight_pill(text, color):
    return html.Div(text, style={
        "background": f"{color}10", "border": f"1px solid {color}28",
        "borderLeft": f"3px solid {color}", "borderRadius": "8px",
        "padding": "10px 14px", "fontSize": "12px", "color": C["text"],
        "fontFamily": FONT, "lineHeight": "1.6", "marginBottom": "9px",
    })

def styled_axes(fig):
    fig.update_xaxes(gridcolor="#F0F0F2", linecolor=C["border"], zeroline=False,
                     tickfont=dict(color=C["muted"], size=10, family=FONT),
                     title_font=dict(color=C["muted"], size=11, family=FONT))
    fig.update_yaxes(gridcolor="#F0F0F2", linecolor="rgba(0,0,0,0)", zeroline=False,
                     tickfont=dict(color=C["muted"], size=10, family=FONT),
                     title_font=dict(color=C["muted"], size=11, family=FONT))
    return fig

# ── Layout ────────────────────────────────────────────────────────────────────
app.layout = html.Div(style={"background": C["bg"], "minHeight": "100vh", "fontFamily": FONT, "color": C["text"]}, children=[

    # HEADER
    html.Div([
        html.Div([
            html.Span("📊", style={"fontSize": "22px", "marginRight": "12px"}),
            html.Div([
                html.H1("Workplace Productivity Analytics", style={
                    "margin": "0", "fontSize": "17px", "fontWeight": "600",
                    "color": C["text"], "fontFamily": FONT, "letterSpacing": "-0.3px",
                }),
                html.P("AI Workplace Productivity Dataset · 4,500 Employees · 2026",
                       style={"margin": "2px 0 0", "color": C["muted"], "fontSize": "12px", "fontFamily": FONT}),
            ]),
        ], style={"display": "flex", "alignItems": "center"}),

        html.Div([
            html.Div([
                html.Label("Job Role", style={"fontSize": "11px", "fontWeight": "500", "color": C["muted"],
                                              "display": "block", "marginBottom": "4px", "fontFamily": FONT}),
                dcc.Dropdown(id="role-filter",
                    options=[{"label": "All Roles", "value": "ALL"}] + [{"label": r, "value": r} for r in JOB_ROLES],
                    value="ALL", clearable=False,
                    style={"width": "155px", "fontFamily": FONT, "fontSize": "13px"}),
            ]),
            html.Div(style={"width": "1px", "background": C["border"], "margin": "0 18px"}),
            html.Div([
                html.Label("Experience (yrs)", style={"fontSize": "11px", "fontWeight": "500", "color": C["muted"],
                                                       "display": "block", "marginBottom": "4px", "fontFamily": FONT}),
                dcc.RangeSlider(id="exp-slider", min=EXP_MIN, max=EXP_MAX, step=1,
                    value=[EXP_MIN, EXP_MAX],
                    marks={EXP_MIN: str(EXP_MIN), 10: "10", EXP_MAX: str(EXP_MAX)},
                    tooltip={"placement": "bottom", "always_visible": False}),
            ], style={"width": "210px"}),
            html.Div(style={"width": "1px", "background": C["border"], "margin": "0 18px"}),
            html.Div([
                html.Label("Burnout Level", style={"fontSize": "11px", "fontWeight": "500", "color": C["muted"],
                                                    "display": "block", "marginBottom": "4px", "fontFamily": FONT}),
                dcc.Dropdown(id="burnout-filter",
                    options=[{"label": "All Levels", "value": "ALL"}] + [{"label": l, "value": l} for l in ["Low","Medium","High"]],
                    value="ALL", clearable=False,
                    style={"width": "140px", "fontFamily": FONT, "fontSize": "13px"}),
            ]),
        ], style={"display": "flex", "alignItems": "flex-end"}),

    ], style={
        "background": "rgba(255,255,255,0.88)", "backdropFilter": "blur(20px)",
        "WebkitBackdropFilter": "blur(20px)", "borderBottom": f"1px solid {C['border']}",
        "padding": "15px 36px", "display": "flex", "justifyContent": "space-between",
        "alignItems": "center", "position": "sticky", "top": "0", "zIndex": "100",
        "boxShadow": "0 1px 6px rgba(0,0,0,0.06)",
    }),

    # BODY
    html.Div(style={"padding": "24px 36px", "maxWidth": "1440px", "margin": "0 auto"}, children=[

        section_title("At a Glance"),
        html.Div([
            kpi_card("kpi-count",    "👥", "Employees",        "4,500", "in dataset",                   C["accent"]),
            kpi_card("kpi-prod",     "⚡", "Avg Productivity",  "—",     "out of 100",                   C["accent"]),
            kpi_card("kpi-burnout",  "🔥", "High Burnout",      "—",     "of workforce",                 C["warn"]),
            kpi_card("kpi-top",      "🏆", "Top Performer",     "—",     "highest avg score",            C["ok"]),
            kpi_card("kpi-meetings", "📅", "Meetings Impact",   "—",     "r with productivity",          C["amber"]),
            kpi_card("kpi-ai",       "🤖", "AI Adoption",       "—",     "r with productivity",          C["purple"]),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap"}),

        section_title("Productivity by Role"),
        html.Div([
            chart_card("chart-prod-role", 340),
            chart_card("chart-prod-dist", 340),
        ], style={"display": "flex", "gap": "14px"}),

        section_title("Burnout Analysis"),
        html.Div([
            chart_card("chart-burnout-heatmap", 340),
            chart_card("chart-burnout-box", 340),
        ], style={"display": "flex", "gap": "14px"}),

        section_title("AI Adoption & Career Growth"),
        html.Div([
            chart_card("chart-ai-prod", 340),
            chart_card("chart-exp-prod", 340),
        ], style={"display": "flex", "gap": "14px"}),

        section_title("Role Profile & Pressure Impact"),
        html.Div([
            html.Div([
                html.Div([
                    html.Label("Compare Roles", style={"fontSize": "11px", "fontWeight": "500",
                                                        "color": C["muted"], "fontFamily": FONT,
                                                        "padding": "14px 16px 0", "display": "block"}),
                    dcc.Dropdown(id="radar-roles",
                        options=[{"label": r, "value": r} for r in JOB_ROLES],
                        value=["Developer", "Manager"], multi=True, clearable=False,
                        style={"margin": "6px 12px 0", "fontFamily": FONT, "fontSize": "12px"}),
                ]),
                dcc.Graph(id="chart-radar", config={"displayModeBar": False}, style={"height": "310px"}),
            ], style={
                "flex": "1", "background": C["surface"], "borderRadius": "16px",
                "border": f"1px solid {C['border']}", "boxShadow": "0 2px 8px rgba(0,0,0,0.05)",
                "paddingBottom": "6px",
            }),
            chart_card("chart-pressure-burnout", 340),
        ], style={"display": "flex", "gap": "14px"}),

        section_title("Key Insights & Meeting Overload"),
        html.Div([
            html.Div([
                html.Div("🔍  Auto Insights", style={
                    "fontSize": "13px", "fontWeight": "600", "color": C["text"],
                    "fontFamily": FONT, "padding": "16px 16px 12px",
                    "borderBottom": f"1px solid {C['border']}",
                }),
                html.Div(id="insights-panel", style={"padding": "12px 14px"}),
            ], style={
                "width": "290px", "flexShrink": "0", "background": C["surface"],
                "borderRadius": "16px", "border": f"1px solid {C['border']}",
                "boxShadow": "0 2px 8px rgba(0,0,0,0.05)", "alignSelf": "flex-start",
            }),
            chart_card("chart-meetings", 430),
        ], style={"display": "flex", "gap": "14px", "alignItems": "flex-start"}),

        html.Div("Business Analytics Portfolio · AI Workplace Productivity Dataset · Kaggle 2026",
                 style={"textAlign": "center", "color": C["muted"], "fontSize": "11px",
                        "fontFamily": FONT, "padding": "32px 0 16px"}),
    ]),
])

# ── Helpers ───────────────────────────────────────────────────────────────────
def apply_filters(role, exp_range, burnout):
    dff = df.copy()
    if role != "ALL":
        dff = dff[dff["job_role"] == role]
    dff = dff[(dff["experience_years"] >= exp_range[0]) & (dff["experience_years"] <= exp_range[1])]
    if burnout != "ALL":
        dff = dff[dff["burnout_risk_level"] == burnout]
    return dff

INPUTS = [Input("role-filter","value"), Input("exp-slider","value"), Input("burnout-filter","value")]

# ── KPIs ──────────────────────────────────────────────────────────────────────
@callback(
    Output("kpi-count","children"), Output("kpi-prod","children"),
    Output("kpi-burnout","children"), Output("kpi-top","children"),
    Output("kpi-meetings","children"), Output("kpi-ai","children"),
    *INPUTS,
)
def update_kpis(role, exp_range, burnout):
    dff = apply_filters(role, exp_range, burnout)
    if len(dff) == 0: return ["—"]*6
    return (
        f"{len(dff):,}",
        f"{dff['productivity_score'].mean():.1f}",
        f"{(dff['burnout_risk_level']=='High').mean()*100:.1f}%",
        dff.groupby("job_role")["productivity_score"].mean().idxmax(),
        f"r = {dff['meeting_hours_per_week'].corr(dff['productivity_score']):.2f}",
        f"r = {dff['ai_tool_usage_hours_per_week'].corr(dff['productivity_score']):.2f}",
    )

# ── Productivity by Role ──────────────────────────────────────────────────────
@callback(Output("chart-prod-role","figure"), *INPUTS)
def chart_prod_role(role, exp_range, burnout):
    dff = apply_filters(role, exp_range, burnout)
    role_avg = dff.groupby("job_role")["productivity_score"].mean().sort_values().reset_index()
    overall  = dff["productivity_score"].mean()
    fig = go.Figure()
    for _, row in role_avg.iterrows():
        fig.add_trace(go.Bar(
            x=[row["productivity_score"]], y=[row["job_role"]], orientation="h",
            marker=dict(color=ROLE_COLOR_MAP.get(row["job_role"], C["accent"]), opacity=0.85, line=dict(width=0)),
            text=[f"  {row['productivity_score']:.1f}"], textposition="outside",
            textfont=dict(size=11, color=C["text"], family=FONT), name=row["job_role"],
            hovertemplate=f"<b>{row['job_role']}</b><br>Score: {row['productivity_score']:.1f}<extra></extra>",
        ))
    fig.add_vline(x=overall, line_dash="dot", line_color=C["muted"], line_width=1.5,
                  annotation_text=f"avg {overall:.1f}",
                  annotation_font=dict(color=C["muted"], size=10, family=FONT))
    fig.update_layout(title="Average Productivity Score by Role", xaxis_title="Score",
                      yaxis_title="", showlegend=False, barmode="overlay",
                      xaxis_range=[0,100], **CHART_BASE)
    fig.update_xaxes(gridcolor="#F0F0F2", linecolor=C["border"], tickfont=dict(color=C["muted"], size=10, family=FONT))
    fig.update_yaxes(linecolor="rgba(0,0,0,0)", tickfont=dict(color=C["text"], size=11, family=FONT))
    return fig

# ── Productivity Distribution (violin) ───────────────────────────────────────
@callback(Output("chart-prod-dist","figure"), *INPUTS)
def chart_prod_dist(role, exp_range, burnout):
    dff = apply_filters(role, exp_range, burnout)
    fig = go.Figure()
    for r in JOB_ROLES:
        subset = dff[dff["job_role"]==r]["productivity_score"]
        if len(subset) == 0: continue
        fig.add_trace(go.Violin(
            y=subset, name=r, box_visible=True, meanline_visible=True,
            fillcolor=ROLE_COLOR_MAP.get(r, C["accent"]), opacity=0.65,
            line_color=ROLE_COLOR_MAP.get(r, C["accent"]), points=False,
            hovertemplate=f"<b>{r}</b><br>Median: %{{median:.1f}}<extra></extra>",
        ))
    fig.update_layout(title="Productivity Score Distribution by Role",
                      yaxis_title="Productivity Score", xaxis_title="",
                      showlegend=False, violingap=0.25, **CHART_BASE)
    fig.update_xaxes(gridcolor="#F0F0F2", linecolor=C["border"], tickfont=dict(color=C["text"], size=10, family=FONT))
    fig.update_yaxes(gridcolor="#F0F0F2", linecolor="rgba(0,0,0,0)", tickfont=dict(color=C["muted"], size=10, family=FONT))
    return fig

# ── Burnout Donut Chart ───────────────────────────────────────────────────────
@callback(Output("chart-burnout-heatmap","figure"), *INPUTS)
def chart_burnout_donut(role, exp_range, burnout):
    dff = apply_filters(role, exp_range, "ALL")  # always show all burnout levels
    counts = dff["burnout_risk_level"].value_counts().reindex(["Low","Medium","High"]).fillna(0)
    total  = counts.sum()
    pcts   = (counts / total * 100).round(1)

    fig = go.Figure(go.Pie(
        labels=counts.index.tolist(),
        values=counts.values.tolist(),
        hole=0.62,
        marker=dict(colors=[C["ok"], C["amber"], C["warn"]], line=dict(color="white", width=3)),
        textinfo="label+percent",
        textfont=dict(family=FONT, size=12, color=C["text"]),
        hovertemplate="<b>%{label} Risk</b><br>Employees: %{value:,}<br>Share: %{percent}<extra></extra>",
        direction="clockwise",
        sort=False,
    ))

    # Centre annotation
    high_pct = pcts.get("High", 0)
    fig.add_annotation(
        text=f"<b>{high_pct:.0f}%</b><br><span style='font-size:10px;color:{C['muted']}'>High Risk</span>",
        x=0.5, y=0.5, showarrow=False, align="center",
        font=dict(family=FONT, size=18, color=C["warn"]),
        xref="paper", yref="paper",
    )
    fig.update_layout(
        title="Burnout Risk Distribution",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5,
                    font=dict(size=11, family=FONT), bgcolor="rgba(0,0,0,0)"),
        **{**CHART_BASE, "margin": dict(l=20, r=20, t=56, b=60)},
    )
    return fig

# ── Burnout by Role — Stacked Bar ────────────────────────────────────────────
@callback(Output("chart-burnout-box","figure"), *INPUTS)
def chart_burnout_stacked(role, exp_range, burnout):
    dff = apply_filters(role, exp_range, "ALL")  # always show all burnout levels
    grp  = dff.groupby(["job_role","burnout_risk_level"], observed=True).size().reset_index(name="count")
    total_per_role = grp.groupby("job_role")["count"].transform("sum")
    grp["pct"] = (grp["count"] / total_per_role * 100).round(1)

    color_map = {"Low": C["ok"], "Medium": C["amber"], "High": C["warn"]}
    fig = go.Figure()
    for level in ["Low", "Medium", "High"]:
        subset = grp[grp["burnout_risk_level"] == level]
        fig.add_trace(go.Bar(
            x=subset["job_role"], y=subset["pct"],
            name=level,
            marker_color=color_map[level],
            text=[f"{v:.0f}%" for v in subset["pct"]],
            textposition="inside",
            textfont=dict(size=11, color="white", family=FONT),
            hovertemplate="<b>%{x}</b><br>" + level + " Risk: %{y:.1f}%<extra></extra>",
        ))

    fig.update_layout(
        title="Burnout Risk Breakdown by Role (%)",
        barmode="stack",
        xaxis_title="", yaxis_title="% of Employees",
        yaxis_range=[0, 101],
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5,
                    font=dict(size=11, family=FONT), bgcolor="rgba(0,0,0,0)"),
        **{**CHART_BASE, "margin": dict(l=48, r=24, t=56, b=72)},
    )
    fig.update_xaxes(gridcolor="#F0F0F2", linecolor=C["border"],
                     tickfont=dict(color=C["text"], size=11, family=FONT))
    fig.update_yaxes(gridcolor="#F0F0F2", linecolor="rgba(0,0,0,0)",
                     tickfont=dict(color=C["muted"], size=10, family=FONT))
    return fig

# ── AI Usage vs Productivity ──────────────────────────────────────────────────
@callback(Output("chart-ai-prod","figure"), *INPUTS)
def chart_ai_prod(role, exp_range, burnout):
    dff = apply_filters(role, exp_range, burnout)
    sample = dff.sample(min(900, len(dff)), random_state=42)
    r = dff["ai_tool_usage_hours_per_week"].corr(dff["productivity_score"])
    fig = px.scatter(
        sample, x="ai_tool_usage_hours_per_week", y="productivity_score",
        color="job_role", color_discrete_map=ROLE_COLOR_MAP,
        trendline="ols", trendline_scope="overall", opacity=0.5,
        labels={"ai_tool_usage_hours_per_week":"AI Tool Usage (hrs/week)",
                "productivity_score":"Productivity Score","job_role":""},
        title=f"AI Tool Adoption vs Productivity  (r = {r:.2f})",
    )
    fig.update_traces(marker=dict(size=5, line=dict(width=0)), selector=dict(mode="markers"))
    fig.update_traces(line=dict(color=C["text"], width=2, dash="dot"), selector=dict(type="scatter", mode="lines"))
    fig.update_layout(showlegend=False, **{**CHART_BASE, "margin": dict(l=48, r=24, t=56, b=48)})
    fig.update_xaxes(gridcolor="#F0F0F2", linecolor=C["border"], tickfont=dict(color=C["muted"], size=10, family=FONT))
    fig.update_yaxes(gridcolor="#F0F0F2", linecolor="rgba(0,0,0,0)", tickfont=dict(color=C["muted"], size=10, family=FONT))
    return fig

# ── Experience vs Productivity (career curve) ─────────────────────────────────
@callback(Output("chart-exp-prod","figure"), *INPUTS)
def chart_exp_prod(role, exp_range, burnout):
    dff = apply_filters(role, exp_range, burnout)
    exp_data = dff.groupby(["experience_years","job_role"])["productivity_score"].mean().reset_index()
    fig = go.Figure()
    for r in JOB_ROLES:
        subset = exp_data[exp_data["job_role"]==r].sort_values("experience_years")
        if len(subset) < 2: continue
        fig.add_trace(go.Scatter(
            x=subset["experience_years"], y=subset["productivity_score"],
            mode="lines", name=r,
            line=dict(color=ROLE_COLOR_MAP.get(r, C["accent"]), width=2.5, shape="spline"),
            hovertemplate=f"<b>{r}</b><br>Exp: %{{x}} yrs<br>Score: %{{y:.1f}}<extra></extra>",
        ))
    fig.update_layout(
        title="Experience vs Productivity — Career Growth Curve",
        xaxis_title="Years of Experience", yaxis_title="Avg Productivity Score",
        legend=dict(orientation="v", yanchor="top", y=0.99, xanchor="right", x=0.99,
                    font=dict(size=9, family=FONT),
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor=C["border"], borderwidth=1),
        **{**CHART_BASE, "margin": dict(l=48, r=24, t=56, b=48)},
    )
    fig.update_xaxes(gridcolor="#F0F0F2", linecolor=C["border"], tickfont=dict(color=C["muted"], size=10, family=FONT))
    fig.update_yaxes(gridcolor="#F0F0F2", linecolor="rgba(0,0,0,0)", tickfont=dict(color=C["muted"], size=10, family=FONT))
    return fig

# ── Role Comparison — Lollipop Chart ─────────────────────────────────────────
@callback(Output("chart-radar","figure"), Input("radar-roles","value"), *INPUTS)
def chart_role_compare(radar_roles, role, exp_range, burnout):
    if not radar_roles:
        radar_roles = ["Developer", "Manager"]

    metrics = [
        "ai_tool_usage_hours_per_week",
        "focus_hours_per_day",
        "work_life_balance_score",
        "tasks_automated_percent",
        "meeting_hours_per_week",
    ]
    labels = ["AI Usage", "Focus Hours", "Work-Life Balance", "Automation %", "Meeting Hours"]

    # Normalise 0–1 across full dataset
    role_means = df.groupby("job_role")[metrics].mean()
    norm_df    = (role_means - role_means.min()) / (role_means.max() - role_means.min() + 1e-9)
    norm_df["meeting_hours_per_week"] = 1 - norm_df["meeting_hours_per_week"]

    fig = go.Figure()

    # Background reference lines for each metric
    for i, label in enumerate(labels):
        fig.add_shape(type="line",
            x0=0, x1=1, y0=i, y1=i,
            line=dict(color="#F0F0F2", width=1.5))

    # Plot each selected role as lollipop (line + dot)
    for r in radar_roles:
        if r not in norm_df.index:
            continue
        color = ROLE_COLOR_MAP.get(r, C["accent"])
        raw_means = role_means.loc[r]

        for i, (m, label) in enumerate(zip(metrics, labels)):
            val = norm_df.loc[r, m]
            raw = raw_means[m]
            # Stem line from 0 to dot
            fig.add_shape(type="line",
                x0=0, x1=val, y0=i, y1=i,
                line=dict(color=color, width=2.5, dash="solid"),
                opacity=0.5)

        # Dots — one trace per role so legend works
        vals = [norm_df.loc[r, m] for m in metrics]
        raw_vals = [role_means.loc[r, m] for m in metrics]
        hover_texts = [
            f"<b>{r}</b><br>{label}<br>Score: {v:.2f}<br>Raw: {rv:.1f}"
            for label, v, rv in zip(labels, vals, raw_vals)
        ]
        fig.add_trace(go.Scatter(
            x=vals,
            y=list(range(len(labels))),
            mode="markers",
            name=r,
            marker=dict(
                color=color,
                size=14,
                line=dict(color="white", width=2),
                symbol="circle",
            ),
            text=hover_texts,
            hovertemplate="%{text}<extra></extra>",
        ))

    fig.update_layout(
        title="Role Profile Comparison",
        xaxis=dict(
            range=[-0.05, 1.15],
            gridcolor="#F0F0F2",
            linecolor=C["border"],
            tickvals=[0, 0.25, 0.5, 0.75, 1.0],
            ticktext=["0", "0.25", "0.50", "0.75", "1.0"],
            tickfont=dict(color=C["muted"], size=10, family=FONT),
            title=dict(text="",
                       font=dict(color=C["muted"], size=10, family=FONT)),
            zeroline=True, zerolinecolor=C["border"], zerolinewidth=1,
        ),
        yaxis=dict(
            tickmode="array",
            tickvals=list(range(len(labels))),
            ticktext=labels,
            linecolor="rgba(0,0,0,0)",
            tickfont=dict(color=C["text"], size=11, family=FONT),
            range=[-0.6, len(labels) - 0.4],
        ),
        legend=dict(
            orientation="h", yanchor="top", y=-0.18,
            xanchor="center", x=0.5,
            font=dict(size=11, family=FONT),
            bgcolor="rgba(0,0,0,0)",
        ),
        **{**CHART_BASE, "margin": dict(l=120, r=40, t=56, b=72)},
    )
    return fig

# ── Deadline Pressure vs Burnout ──────────────────────────────────────────────
@callback(Output("chart-pressure-burnout","figure"), *INPUTS)
def chart_pressure(role, exp_range, burnout):
    dff = apply_filters(role, exp_range, burnout)
    pressure = dff.groupby(["deadline_pressure_level","job_role"], observed=True)["burnout_risk_score"].mean().reset_index()
    fig = px.bar(
        pressure, x="deadline_pressure_level", y="burnout_risk_score",
        color="job_role", color_discrete_map=ROLE_COLOR_MAP, barmode="group",
        labels={"deadline_pressure_level":"Deadline Pressure","burnout_risk_score":"Avg Burnout Score","job_role":"Role"},
        title="Deadline Pressure vs Burnout by Role",
        category_orders={"deadline_pressure_level":["Low","Medium","High"]},
    )
    fig.update_traces(textposition="none")  # remove overlapping text labels
    fig.update_layout(yaxis_range=[0,11],
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5,
                    font=dict(size=10, family=FONT), bgcolor="rgba(0,0,0,0)"),
        **{**CHART_BASE, "margin": dict(l=48, r=24, t=56, b=100)})
    fig.update_xaxes(gridcolor="#F0F0F2", linecolor=C["border"], tickfont=dict(color=C["text"], size=11, family=FONT))
    fig.update_yaxes(gridcolor="#F0F0F2", linecolor="rgba(0,0,0,0)", tickfont=dict(color=C["muted"], size=10, family=FONT))
    return fig

# ── Meeting Overload vs Productivity ─────────────────────────────────────────
@callback(Output("chart-meetings","figure"), *INPUTS)
def chart_meetings(role, exp_range, burnout):
    dff = apply_filters(role, exp_range, burnout)
    r   = dff["meeting_hours_per_week"].corr(dff["productivity_score"])
    sample = dff.sample(min(900, len(dff)), random_state=7)
    fig = px.scatter(
        sample, x="meeting_hours_per_week", y="productivity_score",
        color="job_role", color_discrete_map=ROLE_COLOR_MAP,
        size="focus_hours_per_day", size_max=12,
        trendline="ols", trendline_scope="overall", opacity=0.5,
        labels={"meeting_hours_per_week": "Meeting Hours / Week",
                "productivity_score": "Productivity Score",
                "job_role": "",
                "focus_hours_per_day": "Focus Hrs/Day"},
        title=f"Meeting Overload vs Productivity  (r = {r:.2f})  ·  bubble size = focus hours",
    )
    fig.update_traces(marker=dict(line=dict(width=0)), selector=dict(mode="markers"))
    fig.update_traces(line=dict(color=C["warn"], width=2.5, dash="dot"),
                      selector=dict(type="scatter", mode="lines"))
    fig.update_layout(
        legend=dict(orientation="v", yanchor="top", y=0.99, xanchor="right", x=0.99,
                    font=dict(size=9, family=FONT),
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor=C["border"], borderwidth=1),
        **{**CHART_BASE, "margin": dict(l=48, r=24, t=56, b=48)},
    )
    fig.update_xaxes(gridcolor="#F0F0F2", linecolor=C["border"], tickfont=dict(color=C["muted"], size=10, family=FONT))
    fig.update_yaxes(gridcolor="#F0F0F2", linecolor="rgba(0,0,0,0)", tickfont=dict(color=C["muted"], size=10, family=FONT))
    return fig

# ── Auto Insights Panel ───────────────────────────────────────────────────────
@callback(Output("insights-panel","children"), *INPUTS)
def update_insights(role, exp_range, burnout):
    dff = apply_filters(role, exp_range, burnout)
    if len(dff) == 0:
        return [html.P("No data for selected filters.", style={"color": C["muted"], "fontSize": "12px"})]

    ins = []

    burnout_pct = (dff["burnout_risk_level"]=="High").mean()*100
    ins.append(insight_pill(
        f"🔥 {burnout_pct:.1f}% at High burnout risk — "
        f"{'critical. Immediate HR action needed.' if burnout_pct>70 else 'above healthy threshold.'}",
        C["warn"]
    ))

    if role == "ALL":
        role_avg = dff.groupby("job_role")["productivity_score"].mean()
        top_r, bot_r = role_avg.idxmax(), role_avg.idxmin()
        gap = role_avg.max() - role_avg.min()
        ins.append(insight_pill(
            f"🏆 {top_r}s outperform {bot_r}s by {gap:.1f} pts — a {gap/role_avg.min()*100:.0f}% performance gap driven by structural differences.",
            C["ok"]
        ))

    m_corr = dff["meeting_hours_per_week"].corr(dff["productivity_score"])
    avg_m  = dff["meeting_hours_per_week"].mean()
    ins.append(insight_pill(
        f"📅 Avg {avg_m:.1f} meeting hrs/wk. r = {m_corr:.2f} with productivity — "
        f"{'cutting meetings is the #1 lever for performance gains.' if m_corr < -0.35 else 'moderate load.'}",
        C["amber"]
    ))

    ai_corr = dff["ai_tool_usage_hours_per_week"].corr(dff["productivity_score"])
    avg_ai  = dff["ai_tool_usage_hours_per_week"].mean()
    ins.append(insight_pill(
        f"🤖 {avg_ai:.1f} avg AI hrs/wk with r = {ai_corr:.2f} impact. "
        f"{'High adopters measurably outperform peers.' if ai_corr>0.4 else 'Moderate AI impact.'}",
        C["purple"]
    ))

    exp_corr = dff["experience_years"].corr(dff["productivity_score"])
    ins.append(insight_pill(
        f"📈 Experience → productivity r = {exp_corr:.2f}. "
        f"{'Senior staff show significantly higher output.' if exp_corr>0.3 else 'Experience has moderate impact here.'}",
        C["accent"]
    ))

    return ins

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  ✓ Dashboard ready → http://127.0.0.1:8050\n")
    app.run(debug=False, port=8050)
