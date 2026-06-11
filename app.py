"""
Dynamic Hotel Revenue Management System
Streamlit Dashboard — 5 tabs
"""
import os, sys, pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
from utils.features import engineer_features

# ── Config ───────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hotel Revenue Management",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE   = os.path.dirname(__file__)
DATA   = os.path.join(BASE, "data", "hotel_data_enriched.csv")
MODELS = os.path.join(BASE, "models")

CLUSTER_ORD  = {"Low": 0, "Medium": 1, "High": 2, "Peak": 3}
CLUSTER_COLS = {"Low": "#60a5fa", "Medium": "#34d399", "High": "#f59e0b", "Peak": "#ef4444"}
SEASON_ORDER = ["Monsoon", "Off-season", "Summer", "Festive", "Peak Winter"]

# ── Loaders ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(DATA, parse_dates=["date"])
    return df

@st.cache_resource
def load_models():
    km          = pickle.load(open(os.path.join(MODELS, "kmeans.pkl"), "rb"))
    scaler      = pickle.load(open(os.path.join(MODELS, "scaler.pkl"), "rb"))
    cluster_map = pickle.load(open(os.path.join(MODELS, "cluster_map.pkl"), "rb"))
    tree        = pickle.load(open(os.path.join(MODELS, "pricing_tree.pkl"), "rb"))
    return km, scaler, cluster_map, tree

df            = load_data()
km, scaler, cluster_map, tree = load_models()

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏨 Filters")
    hotels    = ["All"] + sorted(df["hotel_name"].unique().tolist())
    sel_hotel = st.selectbox("Hotel", hotels)
    sel_rooms = st.multiselect("Room type", sorted(df["room_type"].unique()), default=sorted(df["room_type"].unique()))
    sel_year  = st.multiselect("Year", sorted(df["year"].unique()), default=sorted(df["year"].unique()))
    st.markdown("---")
    st.caption("Built with K-Means + Decision Tree · Shivain")

def filtered(d):
    if sel_hotel != "All":
        d = d[d["hotel_name"] == sel_hotel]
    if sel_rooms:
        d = d[d["room_type"].isin(sel_rooms)]
    if sel_year:
        d = d[d["year"].isin(sel_year)]
    return d

dff = filtered(df)

# ── Helpers ──────────────────────────────────────────────────────────────────
def kpi(col, label, value, delta=None, prefix="", suffix=""):
    col.metric(label, f"{prefix}{value:,.0f}{suffix}", delta)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Executive", "📈 Demand", "💰 Pricing", "🏦 Revenue", "🔮 What-If"
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — EXECUTIVE DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Executive Summary")
    c1,c2,c3,c4,c5 = st.columns(5)
    kpi(c1, "Total Revenue",    dff["revenue"].sum(),          prefix="₹")
    kpi(c2, "Avg RevPAR",       dff["revpar"].mean(),          prefix="₹")
    kpi(c3, "Avg ADR",          dff["adr"].mean(),             prefix="₹")
    kpi(c4, "Avg Occupancy",    dff["occupancy_rate"].mean()*100, suffix="%")
    kpi(c5, "Revenue Gain Est.", dff["revenue_gain"].sum(),    prefix="₹")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        rev_trend = (
            dff.groupby(dff["date"].dt.to_period("M"))["revenue"]
               .sum().reset_index()
        )
        rev_trend["date"] = rev_trend["date"].astype(str)
        fig = px.line(rev_trend, x="date", y="revenue",
                      title="Monthly Revenue Trend",
                      labels={"revenue": "Revenue (₹)", "date": "Month"})
        fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        cluster_rev = dff.groupby("demand_cluster")["revenue"].sum().reset_index()
        fig2 = px.pie(cluster_rev, names="demand_cluster", values="revenue",
                      title="Revenue by Demand Cluster",
                      color="demand_cluster",
                      color_discrete_map=CLUSTER_COLS)
        fig2.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        hotel_kpi = dff.groupby("hotel_name").agg(
            RevPAR=("revpar","mean"), ADR=("adr","mean"),
            Occupancy=("occupancy_rate","mean")
        ).round(2).reset_index()
        hotel_kpi["Occupancy"] = (hotel_kpi["Occupancy"]*100).round(1)
        st.dataframe(hotel_kpi, use_container_width=True, height=200)

    with col4:
        season_rev = dff.groupby("season")["revpar"].mean().reset_index()
        fig3 = px.bar(season_rev, x="season", y="revpar",
                      title="Avg RevPAR by Season",
                      color="revpar", color_continuous_scale="RdYlGn")
        fig3.update_layout(height=230, margin=dict(t=40,b=20,l=20,r=20), coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — DEMAND DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Demand Analysis")

    col1, col2 = st.columns(2)
    with col1:
        scatter = dff.sample(min(3000, len(dff)), random_state=42)
        fig = px.scatter(scatter, x="occupancy_rate", y="demand_score",
                         color="demand_cluster",
                         color_discrete_map=CLUSTER_COLS,
                         title="K-Means Demand Clusters",
                         labels={"occupancy_rate":"Occupancy Rate","demand_score":"Demand Score"},
                         opacity=0.6, size_max=5)
        fig.update_layout(height=360, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        occ_month = dff.groupby("month")["occupancy_rate"].mean().reset_index()
        occ_month["month_name"] = pd.to_datetime(occ_month["month"], format="%m").dt.strftime("%b")
        fig2 = px.line(occ_month, x="month_name", y="occupancy_rate",
                       markers=True, title="Avg Occupancy by Month",
                       labels={"occupancy_rate":"Occupancy","month_name":"Month"})
        fig2.update_layout(height=360, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        cluster_summary = dff.groupby("demand_cluster").agg(
            Count=("demand_cluster","count"),
            Avg_Occupancy=("occupancy_rate","mean"),
            Avg_ADR=("adr","mean"),
            Avg_RevPAR=("revpar","mean"),
        ).round(2).reset_index()
        cluster_summary["Avg_Occupancy"] = (cluster_summary["Avg_Occupancy"]*100).round(1)
        st.markdown("**Cluster Profile**")
        st.dataframe(cluster_summary, use_container_width=True, height=200)

    with col4:
        event_occ = dff.groupby("is_event")["occupancy_rate"].mean().reset_index()
        event_occ["label"] = event_occ["is_event"].map({0:"No Event",1:"Event Day"})
        hol_occ   = dff.groupby("is_holiday")["occupancy_rate"].mean().reset_index()
        hol_occ["label"] = hol_occ["is_holiday"].map({0:"Normal","1":"Holiday",1:"Holiday"})
        combined  = pd.concat([
            event_occ[["label","occupancy_rate"]],
            hol_occ[["label","occupancy_rate"]]
        ])
        fig3 = px.bar(combined, x="label", y="occupancy_rate",
                      title="Event & Holiday Impact on Occupancy",
                      color="occupancy_rate", color_continuous_scale="Blues")
        fig3.update_layout(height=230, margin=dict(t=40,b=20,l=10,r=10), coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — PRICING DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Pricing Analysis")

    col1, col2 = st.columns(2)
    with col1:
        price_cluster = dff.groupby("demand_cluster").agg(
            Avg_ADR=("adr","mean"),
            Avg_Recommended=("recommended_price","mean"),
        ).round(0).reset_index()
        fig = go.Figure()
        fig.add_bar(name="Current ADR", x=price_cluster["demand_cluster"], y=price_cluster["Avg_ADR"])
        fig.add_bar(name="Recommended",  x=price_cluster["demand_cluster"], y=price_cluster["Avg_Recommended"])
        fig.update_layout(barmode="group", title="ADR vs Recommended Price by Cluster",
                          height=340, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        samp = dff.sample(min(2000, len(dff)), random_state=1)
        fig2 = px.scatter(samp, x="competitor_price", y="adr",
                          color="demand_cluster", color_discrete_map=CLUSTER_COLS,
                          title="Our ADR vs Competitor Price",
                          labels={"competitor_price":"Competitor (₹)","adr":"Our ADR (₹)"},
                          opacity=0.5)
        mn = min(samp["competitor_price"].min(), samp["adr"].min())
        mx = max(samp["competitor_price"].max(), samp["adr"].max())
        fig2.add_shape(type="line", x0=mn, y0=mn, x1=mx, y1=mx,
                       line=dict(dash="dash", color="gray", width=1))
        fig2.update_layout(height=340, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig2, use_container_width=True)

    col3, _ = st.columns([2,1])
    with col3:
        price_rt = dff.groupby("room_type").agg(
            Avg_ADR=("adr","mean"),
            Avg_Recommended=("recommended_price","mean"),
            Avg_Floor=("price_floor","mean"),
            Avg_Ceiling=("price_ceiling","mean"),
        ).round(0).reset_index()
        st.markdown("**Price Bands by Room Type**")
        st.dataframe(price_rt, use_container_width=True, height=200)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — REVENUE DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Revenue Deep-Dive")

    col1, col2 = st.columns(2)
    with col1:
        rev_rt = dff.groupby("room_type")["revenue"].sum().reset_index()
        fig = px.bar(rev_rt, x="room_type", y="revenue",
                     title="Total Revenue by Room Type",
                     color="revenue", color_continuous_scale="Teal")
        fig.update_layout(height=320, margin=dict(t=40,b=20,l=20,r=20), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        rev_city = dff.groupby("city")[["revenue","revenue_gain"]].sum().reset_index()
        fig2 = go.Figure()
        fig2.add_bar(name="Actual Revenue",   x=rev_city["city"], y=rev_city["revenue"])
        fig2.add_bar(name="Estimated Gain",   x=rev_city["city"], y=rev_city["revenue_gain"])
        fig2.update_layout(barmode="stack", title="Revenue + Estimated Gain by City",
                           height=320, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        heatmap_data = dff.groupby(["month","room_type"])["revpar"].mean().unstack().round(0)
        fig3 = px.imshow(heatmap_data,
                         title="RevPAR Heatmap (Month × Room Type)",
                         color_continuous_scale="RdYlGn",
                         labels={"x":"Room Type","y":"Month","color":"RevPAR"})
        fig3.update_layout(height=340, margin=dict(t=40,b=20,l=20,r=20))
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        cancel = dff.groupby("demand_cluster")["cancellation_rate"].mean().reset_index()
        fig4 = px.bar(cancel, x="demand_cluster", y="cancellation_rate",
                      title="Avg Cancellation Rate by Cluster",
                      color="demand_cluster", color_discrete_map=CLUSTER_COLS)
        fig4.update_layout(height=340, margin=dict(t=40,b=20,l=20,r=20), showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 5 — WHAT-IF SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("🔮 Revenue Simulator — What-If Analysis")
    st.caption("Adjust inputs to get a real-time pricing recommendation from the trained model.")

    CLUSTER_FEATURES_ORDER = [
        "occupancy_rate","demand_score","event_impact_score",
        "month_sin","month_cos","is_weekend","is_holiday","is_event",
    ]
    PRICING_FEATURES_ORDER = [
        "occupancy_rate","demand_score","event_impact_score",
        "competitor_gap_ratio","revenue_index","booking_momentum",
        "lead_time_days","cancellation_rate","is_weekend","is_holiday",
        "is_event","month_sin","month_cos","demand_cluster_id",
    ]

    c1, c2, c3 = st.columns(3)
    with c1:
        occ      = st.slider("Occupancy Rate (%)", 10, 99, 72) / 100
        month    = st.slider("Month", 1, 12, 8)
        is_wknd  = int(st.checkbox("Weekend?", value=False))
    with c2:
        is_hol   = int(st.checkbox("Holiday?",  value=False))
        is_evt   = int(st.checkbox("Event?",    value=False))
        lead     = st.slider("Lead Time (days)", 0, 180, 14)
    with c3:
        base_adr = st.number_input("Hotel Base ADR (₹)", 1000, 50000, 5000, step=500)
        comp_p   = st.number_input("Competitor Price (₹)", 500, 60000, 5200, step=500)
        cancel   = st.slider("Cancellation Rate (%)", 0, 45, 12) / 100
        rooms_av = st.slider("Rooms Available", 10, 300, 80)

    if st.button("▶ Get Recommendation", type="primary"):
        m_sin = np.sin(2*np.pi*month/12)
        m_cos = np.cos(2*np.pi*month/12)

        d_score     = occ*0.50 + is_wknd*0.15 + is_hol*0.20 + is_evt*0.15
        evt_impact  = is_evt*0.60 + is_hol*0.30 + is_wknd*0.10
        comp_gap_r  = (comp_p - base_adr) / comp_p if comp_p else 0
        rev_index   = 1.0  # neutral for new prediction
        bk_momentum = rooms_av * occ

        # Cluster prediction
        X_cl = np.array([[occ, d_score, evt_impact, m_sin, m_cos, is_wknd, is_hol, is_evt]])
        X_cl_s = scaler.transform(X_cl)
        cl_id  = int(km.predict(X_cl_s)[0])
        cl_name = cluster_map[cl_id]

        # Pricing prediction
        X_pr = np.array([[
            occ, d_score, evt_impact, comp_gap_r, rev_index,
            bk_momentum, lead, cancel, is_wknd, is_hol, is_evt,
            m_sin, m_cos, cl_id
        ]])
        rec_price = float(tree.predict(X_pr)[0])

        # Apply floor/ceiling from dataset stats
        similar = df[(df["adr"].between(base_adr*0.8, base_adr*1.2))]
        floor   = float(similar["price_floor"].mean())   if len(similar) else base_adr*0.7
        ceiling = float(similar["price_ceiling"].mean()) if len(similar) else base_adr*1.5
        rec_price = float(np.clip(rec_price, floor, ceiling))

        rooms_sold_est  = int(rooms_av * occ)
        rev_actual      = rooms_sold_est * base_adr
        rev_recommended = rooms_sold_est * rec_price
        rev_delta       = rev_recommended - rev_actual

        st.divider()
        ra, rb, rc, rd, re = st.columns(5)
        ra.metric("Demand Cluster",     cl_name)
        rb.metric("Recommended Price",  f"₹{rec_price:,.0f}", f"vs ₹{base_adr:,.0f} base")
        rc.metric("Est. Revenue",       f"₹{rev_recommended:,.0f}")
        rd.metric("Revenue Gain/Loss",  f"₹{rev_delta:+,.0f}")
        re.metric("Rooms Sold Est.",    rooms_sold_est)

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=rec_price,
            delta={"reference": base_adr, "prefix":"₹", "valueformat":",.0f"},
            number={"prefix":"₹", "valueformat":",.0f"},
            title={"text": "Recommended Price"},
            gauge={
                "axis":  {"range": [floor, ceiling]},
                "bar":   {"color": CLUSTER_COLS.get(cl_name, "#60a5fa")},
                "steps": [
                    {"range": [floor, floor+(ceiling-floor)*0.33], "color":"#d1fae5"},
                    {"range": [floor+(ceiling-floor)*0.33, floor+(ceiling-floor)*0.66], "color":"#fef3c7"},
                    {"range": [floor+(ceiling-floor)*0.66, ceiling], "color":"#fee2e2"},
                ],
                "threshold": {"line":{"color":"black","width":2}, "value":base_adr},
            }
        ))
        fig.update_layout(height=280, margin=dict(t=30,b=0,l=20,r=20))
        st.plotly_chart(fig, use_container_width=True)

        st.info(
            f"**Logic:** Demand cluster = **{cl_name}** · "
            f"Occupancy = **{occ*100:.0f}%** · "
            f"{'Event day · ' if is_evt else ''}"
            f"{'Holiday · ' if is_hol else ''}"
            f"{'Weekend · ' if is_wknd else ''}"
            f"Lead time = **{lead}d** · "
            f"Competitor = ₹{comp_p:,}"
        )
