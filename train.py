import os
import argparse
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor
from datetime import datetime

from src.utils.data_utils import load_faang_csv, prepare_features, DATE_COLUMN


def time_series_train_test_split(df: pd.DataFrame, train_ratio: float = 0.8):
    df_sorted = df.sort_values(DATE_COLUMN)
    split_index = int(len(df_sorted) * train_ratio)
    return df_sorted.iloc[:split_index], df_sorted.iloc[split_index:]


def build_pipeline(categorical_columns, numeric_columns, model):
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
            ("numeric", StandardScaler(), numeric_columns),
        ]
    )
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    return pipeline


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def main(csv_path: str, experiment_name: str = "faang-regression", model_dir: str = "models/best_model"):
    os.makedirs(model_dir, exist_ok=True)

    # Set up MLflow with local SQLite tracking
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(experiment_name)

    df = load_faang_csv(csv_path)
    # Keep only necessary columns for sorting and modeling
    if DATE_COLUMN not in df.columns:
        raise ValueError("Date column missing from dataset")

    # Train/test split by time
    train_df, test_df = time_series_train_test_split(df)

    # Prepare features
    X_train, y_train, cat_cols, num_cols = prepare_features(train_df)
    X_test, y_test, _, _ = prepare_features(test_df)

    candidate_models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42),
        "XGBRegressor": XGBRegressor(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            tree_method="hist",
        ),
    }

    best_rmse = float("inf")
    best_run_info = None

    for name, model in candidate_models.items():
        with mlflow.start_run(run_name=name):
            pipe = build_pipeline(cat_cols, num_cols, model)
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            mae, rmse, r2 = evaluate(y_test, preds)

            mlflow.log_metric("MAE", mae)
            mlflow.log_metric("RMSE", rmse)
            mlflow.log_metric("R2", r2)

            # Log model as a pipeline to ensure preprocessing at inference
            mlflow.sklearn.log_model(pipe, artifact_path="model")

            if rmse < best_rmse:
                best_rmse = rmse
                best_run = mlflow.active_run()
                best_run_info = {
                    "run_id": best_run.info.run_id,
                    "model_uri": f"runs:/{best_run.info.run_id}/model",
                    "name": name,
                    "rmse": rmse,
                }

    if best_run_info is None:
        raise RuntimeError("No model was trained")

    # Save best model locally for Streamlit app
    best_model_uri = best_run_info["model_uri"]
    # Load from URI and save locally for app consumption
    best_model = mlflow.sklearn.load_model(best_model_uri)
    mlflow.sklearn.save_model(best_model, path=model_dir)

    print("Best model:", best_run_info)
    print(f"Saved best model to: {model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="Faang.csv", help="Path to FAANG CSV")
    parser.add_argument("--experiment", type=str, default="faang-regression", help="MLflow experiment name")
    parser.add_argument("--model_dir", type=str, default="models/best_model", help="Directory to save best model")
    args = parser.parse_args()
    main(csv_path=args.csv, experiment_name=args.experiment, model_dir=args.model_dir)


