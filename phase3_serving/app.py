import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="GlobalMart Phase 3 Serving", layout="wide")
st.title("GlobalMart Phase 3: Cosmos DB vs. ADX")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Upsert RUs", "7,430.00")
c2.metric("Point Read", "1.00 RU")
c3.metric("Single-Partition", "2.82 RU")
c4.metric("Cross-Partition", "13.76 RU")

ru_df = pd.DataFrame({
    "Operation": ["Point Read", "Single-Partition", "Cross-Partition"],
    "RU_Cost": [1.00, 2.82, 13.76],
})
st.plotly_chart(
    px.bar(ru_df, x="Operation", y="RU_Cost", title="Cosmos DB RU Cost Comparison"),
    use_container_width=True,
)

agg_df = pd.read_csv("adx_agg.csv")
ts_df = pd.read_csv("adx_timeseries.csv")

# Fix date sorting so the line chart isn't tangled
ts_df["event_timestamp"] = pd.to_datetime(ts_df["event_timestamp"])
ts_df = ts_df.sort_values("event_timestamp")

st.subheader("ADX Category Aggregation (p95 & Avg)")
st.dataframe(agg_df, use_container_width=True)

st.plotly_chart(
    px.line(
        ts_df,
        x="event_timestamp",
        y="event_count",
        color="category",
        title="Daily Event Volume by Category",
    ),
    use_container_width=True,
)
