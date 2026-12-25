"""Streamlit app: explore churn, score one customer, score a CSV, inspect the model."""
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src.churn import ID_COL, INTERNET_ADDONS, RAW_FEATURES, clean_data
from src.explain import shap_by_feature

ROOT = Path(__file__).parent
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
LABELS = {
    "tenure": "Tenure (months)", "MonthlyCharges": "Monthly charges ($)", "TotalCharges": "Total charges ($)",
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines", "InternetService": "Internet service", "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup", "DeviceProtection": "Device protection", "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
}
label = lambda c: LABELS.get(c, c)

st.set_page_config(page_title="Telco Churn Predictor", layout="wide")


@st.cache_resource
def load_model():
    return (joblib.load(ROOT / "models/churn_model.joblib"),
            json.loads((ROOT / "models/metadata.json").read_text()))


@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "data/processed/telco_churn_clean.csv")
    return df.assign(churned=(df["Churn"] == "Yes").astype(int))


model, meta = load_model()


def rate_chart(df, col, sort="-x"):
    g = df.groupby(col, observed=True)["churned"].agg(rate="mean", customers="size").reset_index()
    g[col] = g[col].astype(str)
    base = alt.Chart(g).encode(
        y=alt.Y(f"{col}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("rate:Q", title="Churn rate", axis=alt.Axis(format="%", tickCount=5)),
        tooltip=[alt.Tooltip(f"{col}:N", title=label(col)), alt.Tooltip("rate:Q", title="Churn rate", format=".1%"),
                 alt.Tooltip("customers:Q", title="Customers", format=",")])
    return (base.mark_bar(color=BLUE, height=18, cornerRadiusEnd=4)
            + base.mark_text(align="left", dx=5, color="#191919").encode(text=alt.Text("rate:Q", format=".0%"))
            ).properties(height=44 * len(g) + 40)


def overview():
    st.title("Customer churn overview")
    df = load_data()
    a, b = st.columns(2)
    contracts = a.multiselect("Contract", sorted(df["Contract"].unique()), placeholder="All contracts")
    internet = b.multiselect("Internet service", sorted(df["InternetService"].unique()), placeholder="All services")
    if contracts:
        df = df[df["Contract"].isin(contracts)]
    if internet:
        df = df[df["InternetService"].isin(internet)]

    lost = df.loc[df["churned"] == 1, "MonthlyCharges"].sum()
    k = st.columns(4)
    k[0].metric("Customers", f"{len(df):,}")
    k[1].metric("Churn rate", f"{df['churned'].mean():.1%}")
    k[2].metric("Monthly charges lost", f"${lost:,.0f}", help="Combined monthly charges of customers who churned")
    k[3].metric("Share of monthly charges lost", f"{lost / df['MonthlyCharges'].sum():.1%}")

    df = df.assign(band=pd.cut(df["tenure"], [-1, 6, 12, 24, 36, 48, 60, 72],
                               labels=["0-6 months", "7-12 months", "13-24 months", "25-36 months",
                                       "37-48 months", "49-60 months", "61-72 months"]))
    left, right = st.columns(2)
    with left:
        st.subheader("By tenure")
        st.altair_chart(rate_chart(df, "band", sort=None), width="stretch")
        st.subheader("By internet service")
        st.altair_chart(rate_chart(df, "InternetService"), width="stretch")
    with right:
        st.subheader("By contract")
        st.altair_chart(rate_chart(df, "Contract"), width="stretch")
        st.subheader("By payment method")
        st.altair_chart(rate_chart(df, "PaymentMethod"), width="stretch")


def threshold_slider():
    return st.sidebar.slider("Flag a customer when churn risk is at least", 0.10, 0.70, meta["threshold"], 0.01,
                             help="Lower: catch more churners, with more false alarms. "
                                  f"{meta['threshold']:.2f} gave the best F1 on training data.")


def predict_one():
    st.title("Predict one customer")
    threshold = threshold_slider()
    left, right = st.columns([3, 2], gap="large")
    with left:
        c = st.columns(3)
        v = {}
        with c[0]:
            st.markdown("**Customer**")
            v["gender"] = st.selectbox("Gender", ["Female", "Male"])
            for col in ["SeniorCitizen", "Partner", "Dependents"]:
                v[col] = st.selectbox(label(col), ["No", "Yes"])
        with c[1]:
            st.markdown("**Contract and billing**")
            v["Contract"] = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            v["PaymentMethod"] = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
            v["PaperlessBilling"] = st.selectbox("Paperless billing", ["Yes", "No"])
            v["tenure"] = st.number_input("Tenure (months)", 0, 72, 6)
            v["MonthlyCharges"] = st.number_input("Monthly charges ($)", 18.0, 120.0, 80.0, 1.0)
        with c[2]:
            st.markdown("**Services**")
            v["PhoneService"] = st.selectbox("Phone service", ["Yes", "No"])
            v["MultipleLines"] = "Yes" if st.checkbox("Multiple lines", disabled=v["PhoneService"] == "No") \
                and v["PhoneService"] == "Yes" else "No"
            v["InternetService"] = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
            for col in INTERNET_ADDONS:
                on = st.checkbox(label(col), disabled=v["InternetService"] == "No")
                v[col] = "Yes" if on and v["InternetService"] != "No" else "No"
        # Past bills are not known here, so assume the current price applied throughout
        v["TotalCharges"] = v["tenure"] * v["MonthlyCharges"]

    row = clean_data(pd.DataFrame([v]))
    risk = float(model.predict_proba(row)[0, 1])
    with right:
        st.metric("Churn risk", f"{risk:.0%}", f"{risk / meta['base_rate']:.1f}x the average customer", delta_color="off", delta_arrow="off")
        st.progress(risk)
        if risk >= threshold:
            st.warning(f"**At risk.** Above your {threshold:.0%} threshold: contact this customer.")
        else:
            st.success(f"**Low risk.** Below your {threshold:.0%} threshold.")

        s = shap_by_feature(model, row).iloc[0].sort_values(key=abs, ascending=False).head(7)
        why = pd.DataFrame({"feature": [f"{label(c)}: {row[c].iloc[0]:g}" if isinstance(row[c].iloc[0], (int, float))
                                        or hasattr(row[c].iloc[0], "dtype") else f"{label(c)}: {row[c].iloc[0]}"
                                        for c in s.index],
                            "effect": s.values, "direction": ["Raises" if x > 0 else "Lowers" for x in s]})
        st.markdown("**What drives this prediction**")
        st.altair_chart(alt.Chart(why).mark_bar(height=16, cornerRadiusEnd=4).encode(
            y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=230)),
            x=alt.X("effect:Q", title="Effect on risk (log-odds)"),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises", "Lowers"], range=[ORANGE, BLUE]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["feature", "direction", alt.Tooltip("effect:Q", format="+.2f")]).properties(height=290), width="stretch")
        st.caption("These are patterns in past data, not proven causes. "
                   "Total charges are estimated as tenure x monthly charges.")


def predict_batch():
    st.title("Score a customer list")
    threshold = threshold_slider()
    st.write("Upload a CSV with the same columns as the original dataset. The Churn column is not needed.")
    template = pd.read_csv(ROOT / "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns="Churn").head(50)
    st.download_button("Download a sample CSV", template.to_csv(index=False), "sample_customers.csv", "text/csv")
    file = st.file_uploader("Customer CSV", type="csv")
    if file is None:
        return
    try:
        data = clean_data(pd.read_csv(file))
        if data.empty:
            raise ValueError("The file has no customers.")
    except (ValueError, UnicodeDecodeError) as err:  # pandas parsing errors are ValueErrors too
        st.error(f"This file could not be scored. {err}")
        return

    keep = ([ID_COL] if ID_COL in data else []) + ["Contract", "InternetService", "tenure", "MonthlyCharges"]
    out = data[keep].copy()
    out.insert(1 if ID_COL in data else 0, "churn_risk", model.predict_proba(data)[:, 1].round(3))
    out["at_risk"] = (out["churn_risk"] >= threshold).map({True: "Yes", False: "No"})
    shap = shap_by_feature(model, data)
    out["top_risk_driver"] = shap.idxmax(axis=1).map(label).where(shap.max(axis=1) > 0, "None")
    out = out.sort_values("churn_risk", ascending=False)

    flagged = out["at_risk"] == "Yes"
    k = st.columns(3)
    k[0].metric("Customers scored", f"{len(out):,}")
    k[1].metric("At risk", f"{flagged.sum():,}", f"{flagged.mean():.0%} of list", delta_color="off", delta_arrow="off")
    k[2].metric("Monthly charges at risk", f"${out.loc[flagged, 'MonthlyCharges'].sum():,.0f}")
    st.dataframe(out, hide_index=True, width="stretch", column_config={
        "churn_risk": st.column_config.ProgressColumn("Churn risk", format="percent", min_value=0, max_value=1),
        "customerID": "Customer ID", "InternetService": "Internet", "tenure": "Tenure (months)",
        "MonthlyCharges": st.column_config.NumberColumn("Monthly charges", format="$%.2f"),
        "at_risk": "At risk", "top_risk_driver": "Top risk driver"})
    st.download_button("Download results", out.to_csv(index=False), "churn_predictions.csv", "text/csv", type="primary")


def model_page():
    st.title("Model performance")
    st.write(f"**{meta['model']}**, trained on {meta['n_train']:,} customers and tested once on {meta['n_test']:,} "
             f"it had never seen. Results use the {meta['threshold']:.2f} threshold.")
    k = st.columns(5)
    for col, name in zip(k, ["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1"]):
        val, lo, hi = meta["test"][name]
        col.metric(name, f"{val:.3f}")
        col.caption(f"95% range {lo:.2f} to {hi:.2f}")
    c = meta["confusion"]
    st.write(f"Of {c['tp'] + c['fn']} customers who churned, the model caught **{c['tp']}** and missed **{c['fn']}**. "
             f"It also flagged {c['fp']} customers who stayed.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Threshold trade-off")
        cur = pd.DataFrame(meta["threshold_curve"]).melt("threshold", ["Precision", "Recall"], "metric", "value")
        hover = alt.selection_point(fields=["threshold"], nearest=True, on="pointerover", empty=False)
        line = alt.Chart(cur).mark_line(strokeWidth=2).encode(
            x=alt.X("threshold:Q", title="Threshold"), y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("metric:N", scale=alt.Scale(domain=["Precision", "Recall"], range=[BLUE, ORANGE]), legend=alt.Legend(title=None, orient="top")))
        pts = line.mark_point(size=70, filled=True).encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=["metric", alt.Tooltip("threshold:Q", format=".2f"), alt.Tooltip("value:Q", format=".1%")]).add_params(hover)
        rule = alt.Chart(pd.DataFrame({"t": [meta["threshold"]]})).mark_rule(color=GREY).encode(x="t:Q")
        st.altair_chart((line + rule + pts).properties(height=300), width="stretch")
        st.caption("Measured with cross-validation on training data. The vertical line is the chosen threshold.")
    with right:
        st.subheader("Most important features")
        imp = pd.Series(meta["importance"]).head(8).rename("drop").rename_axis("feature").reset_index()
        imp["feature"] = imp["feature"].map(label)
        st.altair_chart(alt.Chart(imp).mark_bar(color=BLUE, height=16, cornerRadiusEnd=4).encode(
            y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)), x=alt.X("drop:Q", title="Drop in PR-AUC when shuffled"),
            tooltip=["feature", alt.Tooltip("drop:Q", format=".3f")]).properties(height=300), width="stretch")
    st.subheader("Models compared (cross-validation)")
    st.dataframe(pd.DataFrame(meta["model_comparison"]).T.style.format("{:.3f}"), width="stretch")
    st.caption("Recall, Precision and F1 here use a 0.50 threshold. Brier measures probability error, so lower is better.")


st.navigation([
    st.Page(overview, title="Overview", icon=":material/bar_chart:", default=True),
    st.Page(predict_one, title="Predict one customer", icon=":material/person_search:", url_path="predict"),
    st.Page(predict_batch, title="Score a list", icon=":material/upload_file:", url_path="batch"),
    st.Page(model_page, title="Model performance", icon=":material/monitoring:", url_path="model"),
]).run()
