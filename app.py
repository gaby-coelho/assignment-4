import json
from datetime import date, datetime, time, timedelta

import duckdb
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import os
st.write(os.listdir('.'))

st.set_page_config(page_title="J&J Express wait times", page_icon="🛒")

DB_FILE = "jj_market_express_updated.duckdb"


# ---------- load once ----------
@st.cache_resource
def get_con():
    return duckdb.connect(DB_FILE, read_only=True)


@st.cache_resource
def get_model():
    model = joblib.load("wait_model.joblib")
    with open("wait_interval.json") as f:
        interval = json.load(f)
    return model, interval


con = get_con()
model, interval = get_model()
stores = con.execute("SELECT store_id, store_name FROM stores ORDER BY store_name").df()

# ---------- customer inputs ----------
st.title("🛒 J&J Express: how long will my order take?")
st.write("Pick a store, a time and how you'd like to get your groceries. "
         "We'll show how busy the store is and how long an order placed now is likely to take.")

col1, col2 = st.columns(2)
with col1:
    store_name = st.selectbox("Store", stores["store_name"])
    channel = st.radio("How will you get your order?", ["curbside", "courier"],
                       format_func=lambda c: "Curbside pickup" if c == "curbside" else "Courier delivery")
with col2:
    day = st.date_input("Date", value=date(2026, 10, 10),
                        min_value=date(2026, 9, 7), max_value=date(2026, 11, 1))
    clock = st.time_input("Time", value=time(19, 0), step=timedelta(minutes=15))

store_id = stores.loc[stores["store_name"] == store_name, "store_id"].iloc[0]
now = datetime.combine(day, clock)

if not (8 <= now.hour <= 20):
    st.warning("Express orders can be placed between 8:00am and 9:00pm. Please choose another time.")
    st.stop()

# ---------- how busy is the store right now? (only data up to `now`) ----------
opening = datetime.combine(day, time(8, 0))
busy = con.execute("""
    WITH times AS (
        SELECT unnest(generate_series(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL 15 MINUTE)) AS t
    )
    SELECT t AS time,
           COUNT(o.order_id) AS open_orders
    FROM times
    LEFT JOIN orders_clean o
      ON o.store_id = ?
     AND o.placed_ts < t
     AND (o.ready_ts  IS NULL OR o.ready_ts  >= t)
     AND (o.cancel_ts IS NULL OR o.cancel_ts >= t)
    GROUP BY t ORDER BY t
""", [opening, now, store_id]).df()

open_now = int(busy["open_orders"].iloc[-1])

# typical number of open orders at this store, same weekday and time, on earlier weeks only
typical = con.execute("""
    WITH past_moments AS (
        SELECT unnest(generate_series(?::TIMESTAMP - INTERVAL 28 DAY, ?::TIMESTAMP - INTERVAL 7 DAY,
                                      INTERVAL 7 DAY)) AS t
    )
    SELECT AVG(n) FROM (
        SELECT t, COUNT(o.order_id) AS n
        FROM past_moments
        LEFT JOIN orders_clean o
          ON o.store_id = ?
         AND o.placed_ts < t
         AND (o.ready_ts  IS NULL OR o.ready_ts  >= t)
         AND (o.cancel_ts IS NULL OR o.cancel_ts >= t)
        WHERE t >= TIMESTAMP '2026-09-07'
        GROUP BY t
    )
""", [now, now, store_id]).fetchone()[0]

st.subheader(f"How busy is {store_name} right now?")
if typical is None or typical == 0:
    level = "busy" if open_now >= 10 else "quiet"
elif open_now > 1.3 * typical:
    level = "busier than usual"
elif open_now < 0.7 * typical:
    level = "quieter than usual"
else:
    level = "about as busy as usual"
st.metric("Orders being prepared right now", open_now,
          help="Compared with the same time on the previous few weeks")
st.write(f"The store is **{level}** for a {now.strftime('%A')} at {now.strftime('%-I:%M %p')}.")

fig = px.area(busy, x="time", y="open_orders",
              title=f"Orders being prepared at {store_name} today, up to {now.strftime('%-I:%M %p')}",
              labels={"time": "Time of day", "open_orders": "Orders being prepared"})
fig.update_traces(line_shape="hv")
st.plotly_chart(fig, width="stretch")

# ---------- predicted wait for a new order placed now ----------
ctx = con.execute("""
    SELECT (SELECT pickers_scheduled FROM staffing
             WHERE store_id = ? AND date = ?::DATE AND hour = ?) AS pickers_scheduled,
           (SELECT temp_c    FROM weather WHERE date = ?::DATE AND hour = ?) AS temp_c,
           (SELECT precip_mm FROM weather WHERE date = ?::DATE AND hour = ?) AS precip_mm
""", [store_id, day, now.hour, day, now.hour, day, now.hour]).df().iloc[0]

typical_basket = interval["median_items"][channel]   # we don't know the basket yet -> typical basket
new_order = pd.DataFrame([{
    "minutes_since_placed": 0,
    "minutes_to_promise": 45 if channel == "curbside" else 35,
    "n_items": typical_basket["n_items"],
    "n_frozen": typical_basket["n_frozen"],
    "basket_value": typical_basket["basket_value"],
    "hour_placed": now.hour,
    "pickers_scheduled": ctx["pickers_scheduled"],
    "temp_c": ctx["temp_c"],
    "precip_mm": ctx["precip_mm"],
    "picking_started": 0,
    "store_open_orders": open_now + 1,     # training data counted the order itself
    "store_id": store_id,
    "channel": channel,
    "weekday": now.strftime("%A"),
}])

point = float(model.predict(new_order)[0])
low = max(5, round(point + interval["low"]))
high = round(point + interval["high"])

st.subheader("Your estimated wait")
what = "handed over at the curb" if channel == "curbside" else "handed to your courier"
st.markdown(f"### {low}–{high} minutes")
st.write(f"An order placed now would most likely be {what} in **{low} to {high} minutes** "
         f"(about {now + timedelta(minutes=low):%-I:%M} to {now + timedelta(minutes=high):%-I:%M %p}). "
         "About 8 in 10 similar orders fell inside this range.")
promise = 45 if channel == "curbside" else 35
if high > promise:
    st.info(f"Heads up: the store is busy, so your order may take longer than our usual {promise}-minute promise.")
