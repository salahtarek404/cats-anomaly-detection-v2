"""Live dashboard: score vs threshold, true anomalies, alerts, latency.

    streamlit run dashboard/app.py      (API_URL defaults to http://localhost:8000)
"""
import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
st.set_page_config(page_title="CATS v2 live", layout="wide")
st.title("CATS v2 · live anomaly scoring")

with st.sidebar:
    n = st.slider("Points shown", 200, 5000, 1500, 100)
    refresh = st.slider("Refresh (s)", 0.5, 10.0, 1.0, 0.5)
    live = st.toggle("Live", value=True)

try:
    stats = requests.get(f"{API}/stats", timeout=3).json()
    rec = pd.DataFrame(requests.get(f"{API}/recent", params={"n": n}, timeout=5).json())
except Exception as exc:  # API not up yet
    st.warning(f"Waiting for the scorer at {API} ({exc})")
    time.sleep(2)
    st.rerun()

c = st.columns(6)
c[0].metric("Model", stats["model"].split("_")[0])
c[1].metric("Messages", f"{stats['messages']:,}")
c[2].metric("Throughput (msg/s)", f"{stats['throughput_msg_s'] or 0:,.0f}")
c[3].metric("End-to-end p95 (ms)", f"{stats['e2e_p95_ms'] or 0:.1f}")
c[4].metric("Model p50 (ms)", f"{stats['model_p50_ms'] or 0:.2f}")
c[5].metric("Online F1", f"{stats['online_f1']:.3f}")

if not rec.empty:
    rec = rec[~rec.warming_up.astype(bool)].copy()
if rec.empty:
    st.info("No scored messages yet. Start the producer.")
else:
    thr = stats["threshold"]
    xs = alt.X("i:Q", title="row", scale=alt.Scale(domain=[int(rec.i.min()), int(rec.i.max())], nice=False))
    base = alt.Chart(rec).encode(x=xs)
    truth = alt.Chart(rec[rec.y == 1]).mark_rule(color="#f2b8b5", opacity=0.6).encode(x=xs)
    line = base.mark_line(color="#3b6ea8", strokeWidth=1).encode(y=alt.Y("score:Q", scale=alt.Scale(type="log"), title="anomaly score"))
    rule = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(color="#c0392b", strokeDash=[6, 4]).encode(y="t:Q")
    alerts = base.transform_filter("datum.alert").mark_point(color="#c0392b", size=18, filled=True).encode(y="score:Q")
    st.altair_chart((truth + line + rule + alerts).properties(height=380), use_container_width=True)
    st.caption("Blue: score · dashed red: threshold · red dots: alerts · pink bands: labelled anomalies")

    st.subheader("Latest alerts")
    al = rec[rec.alert.astype(bool)].tail(20)[["i", "ts", "score", "y", "top_channels", "e2e_ms"]]
    al["top_channels"] = al.top_channels.apply(lambda t: ", ".join(f"{c} {s:.0%}" for c, s in t) if t else "")
    st.dataframe(al.iloc[::-1], use_container_width=True, hide_index=True)

if live:
    time.sleep(refresh)
    st.rerun()
