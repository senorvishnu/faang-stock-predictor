import pandas as pd
import numpy as np
from typing import Tuple, List


DATE_COLUMN = "Date"
TARGET_COLUMN = "Close"


def load_faang_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Parse date
    if DATE_COLUMN in df.columns:
        df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")

    # Coerce numeric columns
    numeric_like_columns = [
        "Open", "High", "Low", "Close", "Adj Close", "Volume",
        "Market Cap", "PE Ratio", "Beta", "EPS", "Forward PE",
        "Revenue", "Gross Profit", "Operating Income", "Net Income",
        "Debt to Equity", "Return on Equity (ROE)", "Current Ratio",
        "Dividends Paid", "Dividend Yield", "Quarterly Revenue Growth",
        "Target Price", "Free Cash Flow", "Operating Margin", "Profit Margin",
        "Cash Ratio", "Quick Ratio", "Price to Book Ratio", "Enterprise Value",
        "Total Debt", "Total Assets", "Total Equity", "Beta (5Y)",
        "Annual Dividend Rate", "Trailing Twelve Months (TTM) Revenue",
        "Trailing Twelve Months (TTM) EBITDA", "Trailing Twelve Months (TTM) Earnings",
    ]

    for col in numeric_like_columns:
        if col in df.columns:
            # Remove commas and scale suffixes if any (e.g., 1M -> 1000000)
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("M", "e6", regex=False)
                .str.replace("B", "e9", regex=False)
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Numerical: median; Categorical: mode
    for col in df.columns:
        if df[col].dtype.kind in "biufc":
            # Handle case where column is all NaN
            if df[col].isna().all():
                df[col] = 0.0  # Default to 0 for all-NaN numeric columns
            else:
                median_value = df[col].median()
                if pd.isna(median_value):
                    df[col] = df[col].fillna(0.0)  # Fallback to 0
                else:
                    df[col] = df[col].fillna(median_value)
        else:
            mode_series = df[col].mode(dropna=True)
            if not mode_series.empty:
                df[col] = df[col].fillna(mode_series.iloc[0])
            else:
                df[col] = df[col].fillna("Unknown")
    return df


def clip_outliers_iqr(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns and df[col].dtype.kind in "biufc":
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    df = coerce_types(df)
    df = impute_missing_values(df)
    df = clip_outliers_iqr(
        df,
        columns=["Open", "High", "Low", "Close", "Adj Close", "Volume", "PE Ratio", "Beta", "EPS"],
    )

    # Define basic feature groups - only include columns that exist and have data
    categorical_columns = [
        col for col in ["Company", "Ticker", "Analyst Recommendation"] 
        if col in df.columns and df[col].nunique() > 1
    ]

    # Only include numeric columns that have meaningful data (not all zeros or NaN)
    potential_numeric_columns = [
        "Open", "High", "Low", "Adj Close", "Volume", "PE Ratio", "Beta", "EPS",
        "Forward PE", "Debt to Equity", "Current Ratio", "Quick Ratio",
        "Price to Book Ratio", "Dividend Yield"
    ]
    
    numeric_columns = []
    for col in potential_numeric_columns:
        if col in df.columns:
            # Check if column has meaningful data (not all zeros or NaN)
            if df[col].dtype.kind in "biufc" and not (df[col] == 0).all() and not df[col].isna().all():
                numeric_columns.append(col)

    # Target
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' not found in dataframe")

    y = df[TARGET_COLUMN]
    X = df[categorical_columns + numeric_columns]
    
    print(f"Using {len(categorical_columns)} categorical and {len(numeric_columns)} numeric features")
    print(f"Categorical: {categorical_columns}")
    print(f"Numeric: {numeric_columns}")
    
    return X, y, categorical_columns, numeric_columns


