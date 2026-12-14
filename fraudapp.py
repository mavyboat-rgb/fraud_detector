"""
--------------------------------------
"""

from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from streamlit_option_menu import option_menu

# =====================================================
# CONFIGURATION
# =====================================================
MODEL_PATH = Path("model_fraud.joblib")
HISTORY_PATH = Path("prediction_history.csv")

# Raw columns every uploaded file must contain
REQUIRED_COLUMNS = ["customer_id", "transaction_amount", "transaction_type", "account_balance",
                    "transaction_date", "channel", "device_type", "location", "merchant_category", "customer_segment"]


# It must match, name for name, the columns the model was trained on.
DEFAULT_MODEL_FEATURES = ["transaction_amount", "transaction_type", "account_balance", "channel",
                        "device_type", "location", "merchant_category", "customer_segment",
                        "customer_txn_count", "amount_ratio", "days_since_last_visit", "is_first_txn",
                        "txn_dayofweek", "is_weekend", "txn_day_of_month", "is_month_end", "is_new_max"]

DISPLAY_COLUMNS = ["transaction_id", "customer_id", "transaction_date", "transaction_amount", "transaction_type",
                    "channel", "merchant_category", "fraud_probability", "risk_level", "prediction"]

PROB_COLUMN = st.column_config.ProgressColumn("Fraud probability", min_value=0.0, max_value=1.0, format="%.2f")

# =====================================================
# PAGE SETUP
# =====================================================
st.set_page_config(page_title="Fraud Detection System", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 14px 18px;}
    </style>
    """,
    unsafe_allow_html=True)


# =====================================================
# HELPERS
# =====================================================
def show_df(df, **kwargs):
    """st.dataframe that works on old and new Streamlit versions."""
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def get_model_features(model):
    """Columns the model expects, in order."""
    names = getattr(model, "feature_names_in_", None)
    return list(names) if names is not None else DEFAULT_MODEL_FEATURES


def read_upload(uploaded):
    if uploaded.name.lower().endswith(".xlsx"):
        return pd.read_excel(uploaded)
    return pd.read_csv(uploaded)


def engineer_features(raw):
    """
    Rebuilds the features exactly as they were built during training.
    """
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower()

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    if df["transaction_date"].isna().any():
        raise ValueError("Some transaction dates are missing or invalid.")

    df["transaction_amount"] = pd.to_numeric(df["transaction_amount"], errors="coerce")
    if df["transaction_amount"].isna().any():
        raise ValueError("Some transaction amounts are missing or not numeric.")

    # Same ordering as training: date first, transaction_id as tiebreaker
    sort_cols = ["transaction_date"]
    if "transaction_id" in df.columns:
        sort_cols.append("transaction_id")
    df = df.sort_values(sort_cols, kind="stable").reset_index(drop=True)

    by_customer = df.groupby("customer_id")
    amounts = by_customer["transaction_amount"]

    # History features
    df["customer_txn_count"] = by_customer.cumcount()
    df["customer_avg_amount"] = amounts.transform(lambda x: x.shift().expanding().mean())
    df["customer_max_amount"] = amounts.transform(lambda x: x.shift().expanding().max())
    df["amount_ratio"] = df["transaction_amount"] / df["customer_avg_amount"].replace(0, np.nan)
    df["days_since_last_visit"] = by_customer["transaction_date"].diff().dt.days
    df["is_first_txn"] = (df["customer_txn_count"] == 0).astype(int)
    df["is_new_max"] = (df["transaction_amount"] > df["customer_max_amount"]).astype(int)

    # Calendar features (both spellings, so either training name works)
    df["txn_dayofweek"] = df["transaction_date"].dt.dayofweek
    df["txn_day_of_week"] = df["txn_dayofweek"]
    df["is_weekend"] = (df["txn_dayofweek"] >= 5).astype(int)
    df["txn_day_of_month"] = df["transaction_date"].dt.day
    df["is_month_end"] = (df["txn_day_of_month"] >= 28).astype(int)

    # First transactions have no history -> 0, as during training
    fill_cols = ["customer_avg_amount", "customer_max_amount", "amount_ratio", "days_since_last_visit"]
    df[fill_cols] = df[fill_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    return df


def score(model, df):
    """Adds fraud_probability to the engineered dataframe."""
    features = get_model_features(model)
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(
            f"The model expects columns the app does not create: {missing}. "
            "Update DEFAULT_MODEL_FEATURES / engineer_features to match training."
        )
    X = df[features]
    out = df.copy()
    if hasattr(model, "predict_proba"):
        out["fraud_probability"] = model.predict_proba(X)[:, 1]
    else:
        out["fraud_probability"] = model.predict(X).astype(float)
    return out


def apply_threshold(df, threshold):
    """Labels and risk bands depend on the sidebar threshold, so they update live."""
    out = df.copy()
    p = out["fraud_probability"]
    out["prediction"] = np.where(p >= threshold, "Fraud", "Legitimate")
    out["risk_level"] = np.select([p >= threshold, p >= threshold / 2], ["High", "Medium"], "Low")
    return out


def log_run(source, df):
    row = pd.DataFrame([{"run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "file": source, "transactions": len(df), "flagged": int((df["prediction"] == "Fraud").sum()),
            "threshold": st.session_state["threshold"]}])
    row.to_csv(HISTORY_PATH, mode="a", header=not HISTORY_PATH.exists(), index=False)


def load_history():
    if HISTORY_PATH.exists():
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame(columns=["run_time", "file", "transactions", "flagged", "threshold"])


def make_demo_data(n=600):
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "transaction_date": rng.choice(pd.date_range("2026-01-01", periods=120), n),
        "transaction_amount": rng.gamma(2.0, 120.0, n).round(2),
        "transaction_type": rng.choice(["Transfer", "Withdrawal", "Deposit", "Payment"], n),
        "channel": rng.choice(["ATM", "Mobile", "POS", "Online"], n),
        "merchant_category": rng.choice(["Retail", "Fuel", "Food", "Electronics"], n),
        "customer_segment": rng.choice(["Standard", "Premium", "Business"], n),
        "device_type": rng.choice(["Android", "iOS", "Desktop"], n),
        "location": rng.choice(["Accra", "Kumasi", "Takoradi", "Tamale"], n),
        "fraud_probability": rng.beta(0.6, 8, n)})
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    return df


def current_results():
    """Scored data for the active threshold: the latest batch, or None."""
    scored = st.session_state.get("scored")
    if scored is None:
        return None
    return apply_threshold(scored, st.session_state["threshold"])


def kpi_row(df):
    flagged = df["prediction"] == "Fraud"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💳 Transactions", f"{len(df):,}")
    c2.metric("🚨 Flagged as fraud", f"{int(flagged.sum()):,}")
    c3.metric("📈 Flag rate", f"{flagged.mean() * 100:.2f}%" if len(df) else "0.00%")
    c4.metric("💰 Amount at risk", f"${df.loc[flagged, 'transaction_amount'].sum():,.2f}")


def flag_rate_by(df, column):
    rate = (df["prediction"].eq("Fraud").groupby(df[column]).mean() * 100).sort_values(ascending=False)
    return rate.rename("Flag rate (%)")


def probability_histogram(df, bins=20):
    counts, edges = np.histogram(df["fraud_probability"], bins=bins, range=(0, 1))
    labels = [f"{edges[i]:.2f}" for i in range(bins)]
    return pd.Series(counts, index=labels, name="Transactions")


def get_feature_importance(model):
    try:
        classifier = model.steps[-1][1]
        preprocessor = model.named_steps["preprocessor"]
        names = preprocessor.get_feature_names_out()
        values = classifier.feature_importances_
        if len(names) != len(values):
            return None
        return (
            pd.Series(values, index=names, name="Importance")
            .sort_values(ascending=False)
            .head(15)
        )
    except Exception:
        return None


# =====================================================
# SIDEBAR
# =====================================================
model = load_model()

with st.sidebar:
    st.title("🛡️ Fraud Detection")

    selected = option_menu(
        menu_title="Main Menu",
        options=["Dashboard", "Batch Prediction", "Analytics", "Prediction History", "Model Information"],
        icons=["speedometer2", "cloud-upload", "bar-chart", "clock-history", "cpu"],
        menu_icon="shield-lock",
        default_index=0,
    )

    st.markdown("---")
    st.subheader("Decision threshold")
    st.slider(
        "Flag as fraud when probability ≥",
        min_value=0.01,
        max_value=0.99,
        value=0.50,
        step=0.01,
        key="threshold",
        help=(
            "Fraud is rare, so model probabilities are usually low. "
            "A threshold below 0.50 catches more fraud but raises false alarms."
        ),
    )

    st.markdown("---")
    if model is None:
        st.error(f"Model file not found: {MODEL_PATH}")
    else:
        st.success("Model loaded")

threshold = st.session_state["threshold"]

# =====================================================
# DASHBOARD
# =====================================================
if selected == "Dashboard":
    st.title("Fraud Detection Dashboard")

    results = current_results()
    using_demo = False

    if results is None:
        st.info(
            "No predictions yet. Go to **Batch Prediction** and upload a file, "
            "or preview the layout with demo data below."
        )
        if st.checkbox("Preview with demo data"):
            results = apply_threshold(make_demo_data(), threshold)
            using_demo = True

    if results is not None:
        if using_demo:
            st.warning("Showing randomly generated demo data, not real predictions.")
        else:
            st.caption(f"Latest batch: {st.session_state.get('source', 'uploaded file')}")

        kpi_row(results)
        st.divider()

        left, right = st.columns(2)
        with left:
            st.subheader("Flag rate by channel")
            st.bar_chart(flag_rate_by(results, "channel"))
        with right:
            st.subheader("Flag rate by transaction type")
            st.bar_chart(flag_rate_by(results, "transaction_type"))

        st.subheader("Flagged transactions over time")
        daily = (
            results["prediction"].eq("Fraud")
            .groupby(results["transaction_date"].dt.date)
            .sum()
            .rename("Flagged")
        )
        st.line_chart(daily)

        st.subheader("Highest-risk transactions")
        top = results.sort_values("fraud_probability", ascending=False).head(10)
        show_df(
            top[[c for c in DISPLAY_COLUMNS if c in top.columns]],
            column_config={"fraud_probability": PROB_COLUMN},
        )

    st.caption("Fraud Detection System | Built with Streamlit • Scikit-learn")

# =====================================================
# BATCH PREDICTION
# =====================================================
elif selected == "Batch Prediction":
    st.title("🔍 Batch Fraud Prediction")
    st.write(
        "Upload a file of transactions. The app builds the behavioural features "
        "(customer history, amount ratios, calendar flags) and scores every row."
    )

    if model is None:
        st.error(f"Cannot predict: `{MODEL_PATH}` was not found next to app.py.")
        st.stop()

    with st.expander("What columns does my file need?", expanded=False):
        st.write("Required columns: " + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS))
        st.write(
            "Optional: `transaction_id` (used to order same-day transactions) and "
            "`is_fraud` (if present, the app also reports how well the model did)."
        )
        template = pd.DataFrame(columns=REQUIRED_COLUMNS + ["transaction_id"])
        st.download_button(
            "Download empty template",
            template.to_csv(index=False).encode("utf-8"),
            file_name="transaction_template.csv",
            mime="text/csv",
        )

    st.info(
        "History features are calculated from the file you upload. A customer's first "
        "transaction in the file is treated as having no history, so upload a file "
        "that contains each customer's earlier transactions too, as in training."
    )

    uploaded = st.file_uploader("Upload transactions (CSV or XLSX)", type=["csv", "xlsx"])

    if uploaded is not None:
        try:
            raw_df = read_upload(uploaded)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()

        st.subheader("Uploaded data")
        st.write(f"{len(raw_df):,} rows, {raw_df.shape[1]} columns")
        show_df(raw_df.head(10))

        if st.button("🚀 Run fraud detection", type="primary"):
            with st.spinner("Engineering features and scoring..."):
                try:
                    engineered = engineer_features(raw_df)
                    scored = score(model, engineered)
                    st.session_state["scored"] = scored
                    st.session_state["source"] = uploaded.name
                    log_run(uploaded.name, apply_threshold(scored, threshold))
                except Exception as e:
                    st.error(f"Error processing the file: {e}")

    results = current_results()
    if results is not None:
        st.divider()
        st.subheader(f"Results for {st.session_state.get('source', 'uploaded file')}")
        kpi_row(results)

        # Evaluation, only when the file carries true labels
        if "is_fraud" in results.columns:
            y_true = results["is_fraud"].astype(int)
            y_pred = results["prediction"].eq("Fraud").astype(int)
            st.markdown("#### Model performance on this file")
            if y_true.sum() == 0:
                st.write("The file contains no fraud cases, so recall and PR-AUC can't be computed.")
            else:
                m1, m2, m3 = st.columns(3)
                m1.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.2f}")
                m2.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.2f}")
                m3.metric(
                    "PR-AUC",
                    f"{average_precision_score(y_true, results['fraud_probability']):.3f}",
                    help=f"A model with no skill scores about {y_true.mean():.3f} (the fraud rate).",
                )
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
                st.write(
                    f"Caught **{tp}** of {tp + fn} frauds, with **{fp}** false alarms "
                    f"and **{fn}** missed."
                )

        tab_flagged, tab_all = st.tabs(["🚨 Flagged only", "📋 All transactions"])
        shown_cols = [c for c in DISPLAY_COLUMNS if c in results.columns]
        with tab_flagged:
            flagged_df = results[results["prediction"] == "Fraud"].sort_values(
                "fraud_probability", ascending=False
            )
            if flagged_df.empty:
                st.write("Nothing flagged at this threshold. Try lowering it in the sidebar.")
            else:
                show_df(flagged_df[shown_cols], column_config={"fraud_probability": PROB_COLUMN})
        with tab_all:
            show_df(results[shown_cols], column_config={"fraud_probability": PROB_COLUMN})

        st.download_button(
            "📥 Download full results (CSV)",
            results.to_csv(index=False).encode("utf-8"),
            file_name="fraud_prediction_results.csv",
            mime="text/csv",
        )

# =====================================================
# ANALYTICS
# =====================================================
elif selected == "Analytics":
    st.title("📊 Analytics")

    results = current_results()
    if results is None:
        st.info("Run a batch prediction first, then come back here to explore the results.")
        st.stop()

    f1, f2, f3 = st.columns(3)
    types = sorted(results["transaction_type"].dropna().unique())
    channels = sorted(results["channel"].dropna().unique())
    merchants = sorted(results["merchant_category"].dropna().unique())
    sel_types = f1.multiselect("Transaction type", types, default=types)
    sel_channels = f2.multiselect("Channel", channels, default=channels)
    sel_merchants = f3.multiselect("Merchant category", merchants, default=merchants)

    view = results[
        results["transaction_type"].isin(sel_types)
        & results["channel"].isin(sel_channels)
        & results["merchant_category"].isin(sel_merchants)
    ]

    if view.empty:
        st.warning("No transactions match these filters.")
        st.stop()

    kpi_row(view)
    st.divider()

    tab1, tab2, tab3 = st.tabs(["Where flags happen", "Amounts", "Risk scores"])

    with tab1:
        options = [c for c in
                   ["channel", "transaction_type", "merchant_category", "customer_segment", "device_type", "location"]
                   if c in view.columns]
        column = st.selectbox("Break down by", options)
        table = (
            view.groupby(column)
            .agg(transactions=("prediction", "size"),
                 flagged=("prediction", lambda s: int((s == "Fraud").sum())))
            .assign(flag_rate_pct=lambda d: (d["flagged"] / d["transactions"] * 100).round(2))
            .sort_values("flag_rate_pct", ascending=False)
            .reset_index()
        )
        st.bar_chart(table.set_index(column)["flag_rate_pct"])
        show_df(table)

    with tab2:
        fig, ax = plt.subplots(figsize=(9, 4))
        legit = view.loc[view["prediction"] == "Legitimate", "transaction_amount"]
        fraud_amounts = view.loc[view["prediction"] == "Fraud", "transaction_amount"]
        upper = view["transaction_amount"].quantile(0.99)
        bins = np.linspace(0, upper, 30)
        ax.hist(legit.clip(upper=upper), bins=bins, alpha=0.6, label="Legitimate", density=True)
        ax.hist(fraud_amounts.clip(upper=upper), bins=bins, alpha=0.6, label="Flagged", density=True)
        ax.set_xlabel("Transaction amount (top 1% clipped)")
        ax.set_ylabel("Density")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    with tab3:
        st.write("Distribution of model fraud probabilities. The threshold is set in the sidebar.")
        st.bar_chart(probability_histogram(view))
        st.write(view["fraud_probability"].describe().round(4).to_frame("fraud_probability").T)

# =====================================================
# PREDICTION HISTORY
# =====================================================
elif selected == "Prediction History":
    st.title("🕑 Prediction History")

    history = load_history()
    if history.empty:
        st.info("No runs recorded yet. Every batch you score is logged here.")
        st.stop()

    history = history.copy()
    history["flag_rate_pct"] = (history["flagged"] / history["transactions"] * 100).round(2)
    show_df(history.sort_values("run_time", ascending=False))

    st.subheader("Flag rate per run")
    st.bar_chart(history.set_index("run_time")["flag_rate_pct"])

    c1, c2 = st.columns(2)
    c1.download_button(
        "📥 Download history",
        history.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history.csv",
        mime="text/csv",
    )
    if c2.button("🗑️ Clear history"):
        HISTORY_PATH.unlink(missing_ok=True)
        st.rerun()

# =====================================================
# MODEL INFORMATION
# =====================================================
elif selected == "Model Information":
    st.title("🧠 Model Information")

    if model is None:
        st.error(f"Model file not found: `{MODEL_PATH}`")
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Model type", type(model.steps[-1][1]).__name__ if hasattr(model, "steps") else type(model).__name__)
    c2.metric("Input features", len(get_model_features(model)))
    c3.metric("Current threshold", f"{threshold:.2f}")

    if hasattr(model, "steps"):
        st.subheader("Pipeline steps")
        for name, step in model.steps:
            st.write(f"**{name}**: `{type(step).__name__}`")

        with st.expander("Classifier parameters"):
            st.json({k: str(v) for k, v in model.steps[-1][1].get_params().items()})

    st.subheader("Features the model expects")
    st.write(", ".join(f"`{c}`" for c in get_model_features(model)))

    importance = get_feature_importance(model)
    if importance is not None:
        st.subheader("Top feature importances")
        st.bar_chart(importance)

    st.subheader("How to read the predictions")
    st.info(
        "Fraud is rare in the training data (about 2%), so probabilities are low and a "
        "0.50 cut-off rarely fires. Use the sidebar threshold to trade missed fraud "
        "against false alarms. If your file includes `is_fraud`, the Batch Prediction "
        "page shows recall, precision and PR-AUC so you can pick a sensible value."
    )