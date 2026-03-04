"""
Carbon Emissions Intelligence Dashboard
Built with Streamlit + Plotly | Data: Our World in Data CO2 Dataset
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Carbon Emissions Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — dark industrial theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0f14;
    color: #e8e8e8;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #13161e;
    border-right: 1px solid #1f2430;
}
[data-testid="stSidebar"] * { color: #c9cdd4 !important; }

/* KPI Cards */
.kpi-card {
    background: linear-gradient(135deg, #1a1e2a 0%, #141820 100%);
    border: 1px solid #252b3b;
    border-radius: 12px;
    padding: 22px 26px;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #00d4aa, #0099ff);
}
.kpi-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #6b7280;
    margin-bottom: 8px;
    font-family: 'Space Mono', monospace;
}
.kpi-value {
    font-size: 32px;
    font-weight: 700;
    color: #f0f4ff;
    line-height: 1.1;
    font-family: 'Space Mono', monospace;
}
.kpi-sub {
    font-size: 13px;
    color: #4b5563;
    margin-top: 6px;
}
.kpi-positive { color: #ef4444; }
.kpi-negative { color: #22c55e; }

/* Section headers */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #00d4aa;
    border-left: 3px solid #00d4aa;
    padding-left: 12px;
    margin: 32px 0 16px 0;
}

/* Insight cards */
.insight-box {
    background: #13161e;
    border: 1px solid #1f2430;
    border-radius: 10px;
    padding: 18px 22px;
    margin-bottom: 12px;
    border-left: 3px solid #0099ff;
    font-size: 14px;
    line-height: 1.7;
    color: #9ca3af;
}
.insight-box strong { color: #e2e8f0; }

/* Dashboard title */
.dash-title {
    font-family: 'Space Mono', monospace;
    font-size: 26px;
    font-weight: 700;
    color: #f0f4ff;
    letter-spacing: -0.02em;
}
.dash-subtitle {
    font-size: 14px;
    color: #4b5563;
    margin-top: 4px;
    font-family: 'DM Sans', sans-serif;
}
.accent { color: #00d4aa; }

/* Plotly chart background consistency */
.js-plotly-plot { border-radius: 10px; }

/* Divider */
.divider {
    height: 1px;
    background: linear-gradient(90deg, #1f2430, transparent);
    margin: 28px 0;
}

/* Hide Streamlit defaults */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PLOTLY THEME DEFAULTS
# ─────────────────────────────────────────────
PLOT_BG   = "#0d0f14"
PAPER_BG  = "#13161e"
GRID_CLR  = "#1f2430"
TEXT_CLR  = "#9ca3af"
ACCENT1   = "#00d4aa"
ACCENT2   = "#0099ff"
ACCENT3   = "#f59e0b"
COLOR_SEQ = px.colors.sequential.Teal

def apply_dark_theme(fig, height=380):
    """Apply consistent dark styling to any Plotly figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(family="DM Sans", color=TEXT_CLR, size=12),
        margin=dict(l=16, r=16, t=40, b=16),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=GRID_CLR),
        xaxis=dict(gridcolor=GRID_CLR, zerolinecolor=GRID_CLR, tickfont=dict(color=TEXT_CLR)),
        yaxis=dict(gridcolor=GRID_CLR, zerolinecolor=GRID_CLR, tickfont=dict(color=TEXT_CLR)),
    )
    return fig


# ─────────────────────────────────────────────
# DATA LOADING & CLEANING
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(path: str = "data/owid-co2-data.csv") -> pd.DataFrame:
    """
    Load and clean the OWID CO2 dataset.
    - Drop rows where both country and year are null.
    - Exclude aggregate regions (continents, World) from country lists.
    - Forward-fill numeric columns within each country group.
    """
    df = pd.read_csv(path)

    # Drop rows missing essential identifiers
    df.dropna(subset=["country", "year"], inplace=True)

    # Convert year to int
    df["year"] = df["year"].astype(int)

    # Forward-fill numeric columns within each country to reduce gaps
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = df.groupby("country")[numeric_cols].transform(
        lambda x: x.fillna(method="ffill")
    )

    # Remove OWID aggregate regions (they contain parentheses or are known aggregates)
    aggregates = [
        "World", "Asia", "Europe", "Africa", "North America", "South America",
        "Oceania", "European Union (27)", "High-income countries",
        "Low-income countries", "Middle-income countries", "Upper-middle-income countries",
        "Lower-middle-income countries",
    ]
    df = df[~df["country"].isin(aggregates)]

    return df


# ─────────────────────────────────────────────
# HELPER UTILITIES
# ─────────────────────────────────────────────
def fmt_mt(val) -> str:
    """Format a million-tonnes value with appropriate suffix."""
    if pd.isna(val):
        return "N/A"
    if val >= 1_000:
        return f"{val/1_000:.2f} Gt"
    return f"{val:.2f} Mt"


def calc_growth(series: pd.Series, years: int = 10) -> float | None:
    """Calculate % growth over the last `years` years in the series."""
    series = series.dropna().sort_index()
    if len(series) < 2:
        return None
    latest_year = series.index.max()
    base_year   = latest_year - years
    if base_year not in series.index:
        # Use nearest available
        candidates = series.index[series.index <= base_year]
        if candidates.empty:
            return None
        base_year = candidates.max()
    base_val   = series[base_year]
    latest_val = series[latest_year]
    if base_val == 0:
        return None
    return ((latest_val - base_val) / abs(base_val)) * 100


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
with st.spinner("Loading dataset…"):
    try:
        df = load_data()
    except FileNotFoundError:
        st.error(
            "**Dataset not found.**  \n"
            "Place `owid-co2-data.csv` inside a `data/` folder next to `app.py`.  \n"
            "Download: https://github.com/owid/co2-data"
        )
        st.stop()


# ─────────────────────────────────────────────
# SIDEBAR FILTERS
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div style='font-family:Space Mono;font-size:14px;font-weight:700;"
        "color:#00d4aa;letter-spacing:0.1em;margin-bottom:4px;'>🌍 FILTERS</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr style='border-color:#1f2430;margin:8px 0 18px 0'>", unsafe_allow_html=True)

    # Country selector
    countries = sorted(df["country"].unique())
    default_country = "United States" if "United States" in countries else countries[0]
    selected_country = st.selectbox("Select Country", countries, index=countries.index(default_country))

    st.markdown("<div style='margin:18px 0 6px 0'></div>", unsafe_allow_html=True)

    # Year range slider
    year_min, year_max = int(df["year"].min()), int(df["year"].max())
    year_range = st.slider(
        "Year Range",
        min_value=year_min,
        max_value=year_max,
        value=(max(year_min, year_max - 50), year_max),
        step=1,
    )

    st.markdown("<hr style='border-color:#1f2430;margin:22px 0 12px 0'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:11px;color:#374151;line-height:1.6;'>"
        "Data: Our World in Data CO₂ Dataset<br>"
        "Units: Million tonnes CO₂ (Mt)"
        "</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# FILTERED DATASETS
# ─────────────────────────────────────────────
country_df = df[df["country"] == selected_country].copy().sort_values("year")
filtered_df = country_df[
    (country_df["year"] >= year_range[0]) & (country_df["year"] <= year_range[1])
]

latest_year_global = int(df["year"].max())
latest_global = df[df["year"] == latest_year_global]


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.markdown(
        f"<div class='dash-title'>Carbon Emissions <span class='accent'>Intelligence</span></div>"
        f"<div class='dash-subtitle'>Tracking CO₂ trends for "
        f"<strong style='color:#e2e8f0'>{selected_country}</strong> "
        f"· {year_range[0]}–{year_range[1]}</div>",
        unsafe_allow_html=True,
    )
with col_badge:
    st.markdown(
        f"<div style='text-align:right;padding-top:8px;"
        f"font-family:Space Mono;font-size:11px;color:#374151;'>"
        f"LATEST DATA<br><span style='color:#00d4aa;font-size:18px;font-weight:700;'>"
        f"{latest_year_global}</span></div>",
        unsafe_allow_html=True,
    )

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# KPI METRICS
# ─────────────────────────────────────────────
latest_row = country_df[country_df["year"] == country_df["year"].max()]

co2_col        = "co2"             # total CO2 (Mt)
co2_per_cap    = "co2_per_capita"
share_col      = "share_global_co2"

latest_co2     = latest_row[co2_col].values[0]        if co2_col in latest_row else np.nan
latest_per_cap = latest_row[co2_per_cap].values[0]    if co2_per_cap in latest_row else np.nan
latest_share   = latest_row[share_col].values[0]      if share_col in latest_row else np.nan

# 10-year growth
growth_pct = calc_growth(
    country_df.set_index("year")[co2_col] if co2_col in country_df else pd.Series(dtype=float),
    years=10,
)

k1, k2, k3, k4 = st.columns(4)

def kpi_html(label, value, sub="", growth=None):
    if growth is not None:
        arrow    = "▲" if growth > 0 else "▼"
        cls      = "kpi-positive" if growth > 0 else "kpi-negative"
        sub_html = f"<div class='kpi-sub {cls}'>{arrow} {abs(growth):.1f}% vs 10 yrs ago</div>"
    else:
        sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    return (
        f"<div class='kpi-card'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div>"
        f"{sub_html}"
        f"</div>"
    )

with k1:
    st.markdown(kpi_html("Total CO₂ Emissions", fmt_mt(latest_co2), sub="Latest year"), unsafe_allow_html=True)
with k2:
    st.markdown(kpi_html("10-Year Growth", f"{growth_pct:+.1f}%" if growth_pct is not None else "N/A",
                         growth=growth_pct if growth_pct is not None else None), unsafe_allow_html=True)
with k3:
    st.markdown(kpi_html("CO₂ per Capita",
                         f"{latest_per_cap:.2f} t" if not pd.isna(latest_per_cap) else "N/A",
                         sub="Tonnes per person"), unsafe_allow_html=True)
with k4:
    st.markdown(kpi_html("Global Share",
                         f"{latest_share:.2f}%" if not pd.isna(latest_share) else "N/A",
                         sub="Of world total"), unsafe_allow_html=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# ROW 1 — Line Chart + Bar Chart
# ─────────────────────────────────────────────
st.markdown("<div class='section-header'>Emissions Trend & Global Rankings</div>", unsafe_allow_html=True)

chart_left, chart_right = st.columns([3, 2])

# — Line Chart: emissions trend for selected country —
with chart_left:
    if filtered_df.empty or co2_col not in filtered_df.columns:
        st.warning("No CO₂ data for this selection.")
    else:
        fig_line = go.Figure()

        # Shaded area
        fig_line.add_trace(go.Scatter(
            x=filtered_df["year"], y=filtered_df[co2_col],
            fill="tozeroy",
            fillcolor="rgba(0,212,170,0.07)",
            line=dict(color=ACCENT1, width=2.5),
            name="Total CO₂",
            hovertemplate="<b>%{x}</b><br>CO₂: %{y:.2f} Mt<extra></extra>",
        ))

        # Per-capita overlay on secondary axis (if available)
        if co2_per_cap in filtered_df.columns:
            fig_line.add_trace(go.Scatter(
                x=filtered_df["year"], y=filtered_df[co2_per_cap],
                line=dict(color=ACCENT3, width=1.5, dash="dot"),
                name="Per Capita (t)",
                yaxis="y2",
                hovertemplate="<b>%{x}</b><br>Per Capita: %{y:.2f} t<extra></extra>",
            ))
            fig_line.update_layout(
                yaxis2=dict(
                    title="Per Capita (t)", overlaying="y", side="right",
                    gridcolor="transparent", tickfont=dict(color=TEXT_CLR),
                )
            )

        fig_line = apply_dark_theme(fig_line, height=360)
        fig_line.update_layout(
            title=dict(text=f"CO₂ Emissions — {selected_country}", font=dict(color="#e2e8f0", size=14)),
            xaxis_title="Year", yaxis_title="Million Tonnes CO₂",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_line, use_container_width=True)


# — Bar Chart: Top 10 emitting countries for latest year —
with chart_right:
    top10 = (
        latest_global[["country", co2_col]]
        .dropna(subset=[co2_col])
        .sort_values(co2_col, ascending=False)
        .head(10)
    )

    if top10.empty:
        st.warning("Not enough data for Top 10 chart.")
    else:
        bar_colors = [ACCENT1 if c == selected_country else ACCENT2 for c in top10["country"]]

        fig_bar = go.Figure(go.Bar(
            x=top10[co2_col],
            y=top10["country"],
            orientation="h",
            marker=dict(color=bar_colors, opacity=0.85),
            hovertemplate="<b>%{y}</b><br>CO₂: %{x:.2f} Mt<extra></extra>",
        ))
        fig_bar = apply_dark_theme(fig_bar, height=360)
        fig_bar.update_layout(
            title=dict(text=f"Top 10 Emitters ({latest_year_global})", font=dict(color="#e2e8f0", size=14)),
            xaxis_title="Million Tonnes CO₂",
            yaxis=dict(autorange="reversed", gridcolor="transparent"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)


st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# ROW 2 — Sector Pie Chart + Cumulative Area
# ─────────────────────────────────────────────
st.markdown("<div class='section-header'>Sector Breakdown & Cumulative Emissions</div>", unsafe_allow_html=True)

pie_col, area_col = st.columns([2, 3])

# — Pie Chart: sector breakdown —
sector_cols = {
    "Coal": "coal_co2",
    "Oil":  "oil_co2",
    "Gas":  "gas_co2",
    "Cement": "cement_co2",
    "Flaring": "flaring_co2",
    "Other industry": "other_industry_co2",
    "Land use": "land_use_change_co2",
}

with pie_col:
    latest_sector = country_df[country_df["year"] == country_df["year"].max()]
    sector_values, sector_labels = [], []
    for label, col in sector_cols.items():
        if col in latest_sector.columns:
            val = latest_sector[col].values[0]
            if not pd.isna(val) and val > 0:
                sector_values.append(val)
                sector_labels.append(label)

    if sector_values:
        fig_pie = go.Figure(go.Pie(
            labels=sector_labels,
            values=sector_values,
            hole=0.52,
            marker=dict(
                colors=["#00d4aa","#0099ff","#f59e0b","#ef4444","#a855f7","#ec4899","#14b8a6"],
                line=dict(color=PLOT_BG, width=2),
            ),
            hovertemplate="<b>%{label}</b><br>%{value:.2f} Mt (%{percent})<extra></extra>",
            textfont=dict(color="#e2e8f0"),
        ))
        fig_pie = apply_dark_theme(fig_pie, height=340)
        fig_pie.update_layout(
            title=dict(text=f"Emissions by Sector ({country_df['year'].max()})", font=dict(color="#e2e8f0", size=14)),
            legend=dict(font=dict(size=11), orientation="v"),
            annotations=[dict(text=selected_country[:12], x=0.5, y=0.5, showarrow=False,
                              font=dict(size=12, color="#6b7280"))],
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("Sector-level data not available for this country/year.")


# — Stacked Area: cumulative sector breakdown over time —
with area_col:
    avail_sectors = {k: v for k, v in sector_cols.items() if v in filtered_df.columns}

    if avail_sectors:
        colors_area = ["#00d4aa","#0099ff","#f59e0b","#ef4444","#a855f7","#ec4899","#14b8a6"]
        fig_area = go.Figure()

        for i, (label, col) in enumerate(avail_sectors.items()):
            col_data = filtered_df[["year", col]].dropna()
            if col_data.empty:
                continue
            fig_area.add_trace(go.Scatter(
                x=col_data["year"], y=col_data[col],
                mode="lines",
                stackgroup="one",
                name=label,
                line=dict(width=0),
                fillcolor=colors_area[i % len(colors_area)],
                hovertemplate=f"<b>{label}</b><br>%{{x}}: %{{y:.2f}} Mt<extra></extra>",
            ))

        fig_area = apply_dark_theme(fig_area, height=340)
        fig_area.update_layout(
            title=dict(text="Cumulative Sector Trend Over Time", font=dict(color="#e2e8f0", size=14)),
            xaxis_title="Year", yaxis_title="Million Tonnes CO₂",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)),
        )
        st.plotly_chart(fig_area, use_container_width=True)
    else:
        st.info("No sector data available for the selected range.")


st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# INSIGHTS SECTION
# ─────────────────────────────────────────────
st.markdown("<div class='section-header'>Automated Insights</div>", unsafe_allow_html=True)

ins_a, ins_b = st.columns(2)

def build_insights(country, cdf, growth, latest_co2, latest_per_cap, top10_df, co2_col):
    insights = []

    # Peak year
    if co2_col in cdf.columns:
        peak_idx = cdf[co2_col].idxmax()
        if not pd.isna(peak_idx):
            peak_yr  = cdf.loc[peak_idx, "year"]
            peak_val = cdf.loc[peak_idx, co2_col]
            insights.append(
                f"<strong>{country}</strong>'s highest recorded CO₂ output was "
                f"<strong>{fmt_mt(peak_val)}</strong> in <strong>{peak_yr}</strong>. "
                f"Comparing to the most recent figure of <strong>{fmt_mt(latest_co2)}</strong> "
                f"reveals the {'decline' if latest_co2 < peak_val else 'continued rise'} in emissions since peak."
            )

    # Growth narrative
    if growth is not None:
        direction = "increased" if growth > 0 else "decreased"
        insights.append(
            f"Over the last decade, <strong>{country}'s</strong> total CO₂ emissions "
            f"have <strong>{direction} by {abs(growth):.1f}%</strong>. "
            + ("This upward trend signals urgent need for decarbonisation policy." if growth > 0
               else "This reduction reflects progress in clean energy transition and efficiency gains.")
        )

    # Global rank
    if not top10_df.empty and co2_col in top10_df.columns:
        ranked = (
            top10_df[["country", co2_col]]
            .dropna(subset=[co2_col])
            .sort_values(co2_col, ascending=False)
            .reset_index(drop=True)
        )
        match = ranked[ranked["country"] == country]
        if not match.empty:
            rank = match.index[0] + 1
            insights.append(
                f"In the most recent year, <strong>{country}</strong> ranks "
                f"<strong>#{rank}</strong> globally by total CO₂ emissions among all countries with available data."
            )

    # Per capita note
    if not pd.isna(latest_per_cap):
        context = (
            "above the global average of ~4.7 t, indicating high per-person energy consumption."
            if latest_per_cap > 4.7
            else "below the global average of ~4.7 t, suggesting relatively low per-person emissions."
        )
        insights.append(
            f"At <strong>{latest_per_cap:.2f} tonnes per person</strong>, "
            f"<strong>{country}'s</strong> per-capita CO₂ footprint is {context}"
        )

    if not insights:
        insights.append("Insufficient data to generate automated insights for this selection.")

    return insights


insights = build_insights(
    selected_country, country_df, growth_pct, latest_co2,
    latest_per_cap, latest_global, co2_col,
)

half = max(1, len(insights) // 2)
with ins_a:
    for txt in insights[:half]:
        st.markdown(f"<div class='insight-box'>{txt}</div>", unsafe_allow_html=True)
with ins_b:
    for txt in insights[half:]:
        st.markdown(f"<div class='insight-box'>{txt}</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown(
    "<div style='margin-top:40px;text-align:center;font-size:11px;"
    "color:#1f2430;font-family:Space Mono;letter-spacing:0.08em;'>"
    "CARBON EMISSIONS INTELLIGENCE DASHBOARD · DATA: OUR WORLD IN DATA · "
    "BUILT WITH STREAMLIT + PLOTLY"
    "</div>",
    unsafe_allow_html=True,
)
