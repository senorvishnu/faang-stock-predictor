import os
import pandas as pd
import numpy as np
import streamlit as st
import mlflow.sklearn
from src.utils.data_utils import load_faang_csv


st.set_page_config(page_title="FAANG Close Price Predictor", layout="wide")
st.title("FAANG Close Price Predictor")
st.caption("Predict closing price from fundamentals and OHLC inputs. Models tracked via MLflow.")


@st.cache_data
def load_data(csv_path: str):
    return load_faang_csv(csv_path)


@st.cache_resource
def load_model(model_dir: str):
    return mlflow.sklearn.load_model(model_dir)


def main():
    default_csv_path = os.path.join(os.path.dirname(__file__), "Faang.csv")
    csv_path = st.sidebar.text_input("CSV path", value=default_csv_path)
    model_dir = st.sidebar.text_input("Model path", value=os.path.join(os.path.dirname(__file__), "models/best_model"))

    with st.sidebar.expander("How to use"):
        st.write("""
        1) Train models by running: `python train.py --csv Faang.csv`.
        2) Ensure `models/best_model` exists (created by training).
        3) Enter features below and click Predict.
        """)

    df = load_data(csv_path)
    st.subheader("Data Preview")
    st.dataframe(df.head(20), use_container_width=True)

    model = None
    try:
        model = load_model(model_dir)
    except Exception as e:
        st.warning(f"Could not load model from {model_dir}. Train first. Error: {e}")

    # Build input form
    st.subheader("Enter Features")
    with st.form("inputs"):
        col1, col2, col3 = st.columns(3)

        companies = sorted(df["Company"].dropna().unique().tolist()) if "Company" in df.columns else []
        tickers = sorted(df["Ticker"].dropna().unique().tolist()) if "Ticker" in df.columns else []
        recos = sorted(df["Analyst Recommendation"].dropna().unique().tolist()) if "Analyst Recommendation" in df.columns else []

        with col1:
            company = st.selectbox("Company", options=companies) if companies else st.text_input("Company")
            ticker = st.selectbox("Ticker", options=tickers) if tickers else st.text_input("Ticker")
            pe = st.number_input("PE Ratio", min_value=0.0, value=float(df["PE Ratio"].median()) if "PE Ratio" in df.columns else 20.0)
            beta = st.number_input("Beta", value=float(df["Beta"].median()) if "Beta" in df.columns else 1.0)
        with col2:
            open_p = st.number_input("Open", min_value=0.0, value=float(df["Open"].median()))
            high_p = st.number_input("High", min_value=0.0, value=float(df["High"].median()))
            low_p = st.number_input("Low", min_value=0.0, value=float(df["Low"].median()))
            eps = st.number_input("EPS", value=float(df["EPS"].median()) if "EPS" in df.columns else 5.0)
        with col3:
            volume = st.number_input("Volume", min_value=0.0, value=float(df["Volume"].median()))
            reco = st.selectbox("Analyst Recommendation", options=recos) if recos else st.text_input("Analyst Recommendation")
            div_yield = st.number_input("Dividend Yield", min_value=0.0, value=float(df["Dividend Yield"].median()) if "Dividend Yield" in df.columns else 0.0)

        submitted = st.form_submit_button("Predict")

    if submitted and model is not None:
        input_row = {
            "Company": company,
            "Ticker": ticker,
            "Analyst Recommendation": reco,
            "Open": open_p,
            "High": high_p,
            "Low": low_p,
            "Adj Close": open_p,  # proxy if user does not provide
            "Volume": volume,
            "PE Ratio": pe,
            "Beta": beta,
            "EPS": eps,
            "Forward PE": pe,
            "Debt to Equity": float(df.get("Debt to Equity", pd.Series([0])).median()) if "Debt to Equity" in df.columns else 0.0,
            "Current Ratio": float(df.get("Current Ratio", pd.Series([1])).median()) if "Current Ratio" in df.columns else 1.0,
            "Quick Ratio": float(df.get("Quick Ratio", pd.Series([1])).median()) if "Quick Ratio" in df.columns else 1.0,
            "Price to Book Ratio": float(df.get("Price to Book Ratio", pd.Series([3])).median()) if "Price to Book Ratio" in df.columns else 3.0,
            "Dividend Yield": div_yield,
            "Close": 0.0,  # placeholder, ignored by pipeline at inference
        }
        input_df = pd.DataFrame([input_row])
        try:
            pred = model.predict(input_df)[0]
            st.success(f"Predicted Close: {pred:,.4f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")


if __name__ == "__main__":
    main()


