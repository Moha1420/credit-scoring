import os
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Credit Scoring", page_icon="💳")
st.title("💳 Credit Scoring")

c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 110, 40)
    income = st.number_input("Monthly income", 0.0, 1e6, 5000.0, step=100.0)
    util = st.slider("Revolving utilization", 0.0, 2.0, 0.3, 0.01)
    debt = st.slider("Debt ratio", 0.0, 5.0, 0.3, 0.01)
    deps = st.number_input("Dependents", 0, 10, 1)
with c2:
    lines = st.number_input("Open credit lines", 0, 40, 6)
    re_loans = st.number_input("Real estate loans", 0, 10, 1)
    d30 = st.number_input("Times 30-59 days late", 0, 20, 0)
    d60 = st.number_input("Times 60-89 days late", 0, 20, 0)
    d90 = st.number_input("Times 90+ days late", 0, 20, 0)

if st.button("Score applicant", type="primary"):
    payload = {"RevolvingUtilizationOfUnsecuredLines": util, "age": age,
               "NumberOfTime30-59DaysPastDueNotWorse": d30, "DebtRatio": debt,
               "MonthlyIncome": income, "NumberOfOpenCreditLinesAndLoans": lines,
               "NumberOfTimes90DaysLate": d90, "NumberRealEstateLoansOrLines": re_loans,
               "NumberOfTime60-89DaysPastDueNotWorse": d60, "NumberOfDependents": deps}
    try:
        r = requests.post(f"{API}/predict", json=payload, timeout=10)
        r.raise_for_status()
        out = r.json()
        m1, m2, m3 = st.columns(3)
        m1.metric("Score", out["score"])
        m2.metric("Prob. of default", f"{out['probability_of_default']:.1%}")
        m3.metric("Decision", out["decision"].upper())
        if out["reasons"]:
            st.subheader("Main reasons for decline")
            for x in out["reasons"]:
                st.write(f"- {x}")
    except Exception as e:
        st.error(f"API error: {e}")
