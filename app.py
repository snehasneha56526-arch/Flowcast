"""FlowCast operator dashboard."""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "artifacts" / "processed" / "flowcast_features.csv"
MODEL_DIR = ROOT / "artifacts" / "models"
st.set_page_config(page_title="FlowCast | Northline Corridor", page_icon="🚦",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {padding-top: 1.8rem; max-width: 1500px;}
[data-testid="stMetric"] {background:#101d31; border:1px solid #263b57; padding:16px; border-radius:12px;}
section[data-testid="stSidebar"] {background:#0b1626;}
</style>
""", unsafe_allow_html=True)
st.title("🚦 FlowCast")
st.caption("Northline Corridor · Traffic intelligence and short-horizon decision support")
if not DATA.exists():
    st.warning("Processed data is not available yet. Open the VS Code terminal and run `python -m flowcast.cli all`.")
    st.stop()
df = pd.read_csv(DATA, parse_dates=["timestamp"])
metrics_path = MODEL_DIR / "metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
pred_path = MODEL_DIR / "test_predictions.csv"
pred = pd.read_csv(pred_path, parse_dates=["timestamp"]) if pred_path.exists() else pd.DataFrame()
pages = ["Live prediction", "Historical trends", "Congestion heatmap", "Road comparison",
         "Model performance", "Feature importance", "Forecast visualisation",
         "Prediction confidence", "Weather vs traffic", "Data quality & upload"]
page = st.sidebar.radio("Workspace", pages)
roads = sorted(df.road_id.dropna().unique())
selected_road = st.sidebar.selectbox("Road segment", roads)
road = df[df.road_id == selected_road].sort_values("timestamp")
latest = road.iloc[-1]
if page == "Live prediction":
    st.subheader("Corridor snapshot")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Latest traffic volume", f"{latest.traffic_volume:,.0f}")
    c2.metric("Average speed", f"{latest.avg_speed:.1f} km/h")
    c3.metric("Congestion", str(latest.congestion_level))
    c4.metric("Accident incidents", int(latest.accident_count))
    st.info("The latest observed state is shown here. Holdout forecasts are available in Forecast visualisation; this dashboard does not pretend historical data is a live sensor feed.")
    st.dataframe(road.tail(25)[["timestamp","traffic_volume","avg_speed","congestion_level","accident_count"]], use_container_width=True)
elif page == "Historical trends":
    st.subheader("Traffic and speed over time")
    fig = px.line(road.tail(1500), x="timestamp", y=["traffic_volume","avg_speed"], title=selected_road)
    st.plotly_chart(fig, use_container_width=True)
    st.plotly_chart(px.box(road.assign(hour=road.timestamp.dt.hour), x="hour", y="traffic_volume",
                           title="Traffic distribution by hour"), use_container_width=True)
elif page == "Congestion heatmap":
    st.subheader("Segment × time congestion heatmap")
    sample = df.tail(5000).copy()
    pivot = sample.pivot_table(index="road_id", columns=sample.timestamp.dt.strftime("%m-%d %H:%M"),
                               values="traffic_volume", aggfunc="mean")
    st.plotly_chart(px.imshow(pivot, aspect="auto", color_continuous_scale="YlOrRd",
                              labels={"color":"Vehicles"}, title="Observed traffic volume heatmap"),
                    use_container_width=True)
elif page == "Road comparison":
    summary = df.groupby(["road_id","road_name"], as_index=False).agg(
        mean_volume=("traffic_volume","mean"), mean_speed=("avg_speed","mean"),
        severe_share=("congestion_level",lambda s:(s=="Severe").mean()))
    st.plotly_chart(px.bar(summary.sort_values("mean_volume",ascending=False), x="road_id",
                           y="mean_volume", title="Average volume by road"), use_container_width=True)
    st.plotly_chart(px.scatter(summary, x="mean_speed", y="mean_volume", color="severe_share",
                               hover_name="road_name", title="Speed vs volume"), use_container_width=True)
elif page == "Model performance":
    st.subheader("Chronological holdout scoreboard")
    if metrics:
        st.write(f"Selected volume model: **{metrics.get('best_volume_model','Not trained')}**")
        st.write(f"Selected congestion model: **{metrics.get('best_congestion_model','Not trained')}**")
        st.dataframe(pd.DataFrame(metrics.get("scoreboard",[])), use_container_width=True)
        st.caption(f"Test window: {metrics.get('test_start')} to {metrics.get('test_end')}")
    else: st.info("Train models with `python -m flowcast.cli train`.")
elif page == "Feature importance":
    items = metrics.get("feature_importance",[])
    if items: st.plotly_chart(px.bar(pd.DataFrame(items), x="importance", y="feature",
                                     orientation="h", title="Tree-model feature importance"), use_container_width=True)
    else: st.info("Feature importance is created after model training.")
elif page == "Forecast visualisation":
    if not pred.empty:
        chosen = pred[pred.road_id == selected_road].sort_values("timestamp").tail(400)
        st.plotly_chart(px.line(chosen, x="timestamp", y=["traffic_volume","predicted_volume"],
                                title="Holdout: observed vs model prediction"), use_container_width=True)
        st.dataframe(chosen.tail(30), use_container_width=True)
    else: st.info("Run model training to create holdout predictions.")
elif page == "Prediction confidence":
    if not pred.empty:
        chosen = pred[pred.road_id == selected_road].sort_values("timestamp").tail(300)
        fig = px.line(chosen, x="timestamp", y="predicted_volume", title="Prediction with residual-based 90% interval")
        fig.add_scatter(x=chosen.timestamp, y=chosen.volume_upper_90, mode="lines", name="Upper 90%")
        fig.add_scatter(x=chosen.timestamp, y=chosen.volume_lower_90, mode="lines", name="Lower 90%")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The interval uses the 90th percentile of absolute holdout residuals. It is a descriptive interval, not a calibrated guarantee.")
    else: st.info("Run model training to create prediction intervals.")
elif page == "Weather vs traffic":
    weather = df.groupby("weather_condition", as_index=False).agg(
        mean_volume=("traffic_volume","mean"), mean_speed=("avg_speed","mean"),
        mean_rainfall=("rainfall","mean"))
    st.plotly_chart(px.bar(weather, x="weather_condition", y="mean_volume",
                           title="Average traffic volume by weather"), use_container_width=True)
    st.plotly_chart(px.scatter(df.sample(min(12000,len(df)), random_state=42),
                               x="visibility", y="avg_speed", color="weather_condition",
                               title="Visibility and observed speed"), use_container_width=True)
else:
    st.subheader("Data quality and source upload")
    quality = ROOT / "artifacts" / "reports" / "data_quality.json"
    if quality.exists(): st.json(json.loads(quality.read_text()))
    upload = st.file_uploader("Upload a replacement CSV for inspection", type=["csv"])
    if upload:
        candidate = pd.read_csv(upload)
        st.success(f"Loaded {len(candidate):,} rows and {len(candidate.columns)} columns for inspection.")
        st.dataframe(candidate.head(20), use_container_width=True)
        st.caption("To use replacement source files in the pipeline, replace the matching file under data/raw/ and rerun the pipeline. Original files are kept in your project copy.")
    st.download_button("Download current data-quality report",
                       data=quality.read_bytes() if quality.exists() else b"No report yet",
                       file_name="data_quality.json", mime="application/json")
