import pandas as pd
import streamlit as st
from core import assess, simulate, train

st.set_page_config(page_title="PauseUPI", page_icon="⏸️")


@st.cache_resource
def load():
    return train(simulate())


b = load()
st.title("⏸️ PauseUPI")
st.caption("Is this payment being made under pressure? Demo on synthetic data.")

p = {
    "amount_vs_usual": st.slider("Amount compared with usual (times)", .1, 60.0, 1.0),
    "balance_share": st.slider("Share of balance being sent", 0.0, 1.0, .1),
    "payee_age_days": st.slider("Days since payee was added", 0, 365, 180),
    "payments_to_payee_24h": st.slider("Earlier payments to this payee today", 0, 10, 0),
    "amount_growth": st.slider("This amount compared with the last one to this payee (times)", .5, 5.0, 1.0),
    "fd_broken_24h": int(st.checkbox("Fixed deposit broken today")),
    "on_call": int(st.checkbox("On a call right now")),
    "night": int(st.checkbox("Late at night")),
}
score, action, why = assess(b, p)
st.metric("Scam pressure risk score", f"{score:.0%}")
(st.success if action == "ALLOW" else st.error)(action)
for reason in why:
    st.write("•", reason)

with st.expander("Model report"):
    st.write("Selected:", b["name"])
    st.dataframe(pd.Series(b["report"], name="test").round(3))
    st.write("Warn rate by payment type", b["warn_rate_by_kind"])
