import json
import numpy as np
import streamlit as st

st.set_page_config(page_title="What should we pay for this car?", layout="wide")
st.title("What should we pay for this car?")
st.caption("Business First ML  |  Used car pricing case  |  Errors measured on test cars the model never saw")

m = json.load(open("model.json"))
opt = m["options"]

# ---- The car and the setting a user can change
st.sidebar.header("The car")
brand = st.sidebar.selectbox("Brand", opt["brand_group"], index=opt["brand_group"].index("Maruti") if "Maruti" in opt["brand_group"] else 0)
age = st.sidebar.slider("Age (years)", m["ranges"]["age"][0], m["ranges"]["age"][1], 5)
km = st.sidebar.number_input("Km driven", 0, 1_000_000, 50_000, step=5_000)
fuel = st.sidebar.selectbox("Fuel", opt["fuel"], index=opt["fuel"].index("Petrol") if "Petrol" in opt["fuel"] else 0)
gearbox = st.sidebar.selectbox("Gearbox", opt["transmission"])
owner = st.sidebar.selectbox("Owners", opt["owner"])
power = st.sidebar.slider("Engine power (bhp)", int(m["ranges"]["power_bhp"][0]), int(m["ranges"]["power_bhp"][1]), 80)
st.sidebar.header("Your setting")
margin = st.sidebar.slider("Safety margin (%)", 0, 40, 10)

# ---- The price formula, on the log of price
w = m["weights"]
log_price = m["intercept"] + w["age"] * age + w["km_driven"] * km + w["power_bhp"] * power
for column, value in [("fuel", fuel), ("transmission", gearbox), ("owner", owner), ("brand_group", brand)]:
    log_price += w.get(f"{column}_{value}", 0.0)      # the first category in each list is the base, weight 0
price = float(np.exp(log_price))
offer = price * (1 - margin / 100)
low, high = price * m["likely_range"][0], price * m["likely_range"][1]

def lakh(x):
    return f"Rs {x / 100000:.2f} lakh"

st.subheader("Model results")
c1, c2, c3 = st.columns(3)
c1.metric("Predicted market price", lakh(price))
c2.metric("Likely range (8 in 10 cars)", f"{low / 100000:.1f} to {high / 100000:.1f} lakh")
band = next(n for n, top in zip(m["band_names"], m["band_edges"][1:]) if price / 100000 < top)
c3.metric("Typical error for this price band", f"{m['band_error'][band]:.0%}")

st.subheader("Business outcome")
b1, b2, b3 = st.columns(3)
b1.metric("Our offer", lakh(offer), f"-{margin}% from predicted")
b2.metric("Test cars overpaid at this margin", f"{m['overpay_by_margin'][str(margin)]:.0%}")
b3.metric("Seller gives up", lakh(price - offer))

st.subheader("The safety margin trade-off")
st.line_chart({"Share of offers above market price": [m["overpay_by_margin"][str(i)] for i in range(41)]})
st.write("Across: safety margin in %. Up: share of test cars where the offer was above the real price.")
if m["band_error"][band] > 0.2 or age >= 12:
    st.warning("The model is weak for cars like this one. Consider sending it to a human inspector.")
