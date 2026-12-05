
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR / "dataset" / "RealEstateDataset"
    / "Real estate valuation data set.xlsx"
)

MODEL_PATH = BASE_DIR / "real_estate_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.pkl"
COMPARISON_PATH = BASE_DIR / "model_comparison.csv"


# ==================================================
# FEATURES AND TARGET
# ==================================================

FEATURES = [
    "X1 transaction date",
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude"
]

TARGET = "Y house price of unit area"


# ==================================================
# LOAD DATASET
# ==================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_excel(DATASET_PATH)

    df.columns = df.columns.str.strip()

    required = FEATURES + [TARGET]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df.drop_duplicates()

    for col in required:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(subset=required)

    if df.empty:
        raise ValueError("Dataset is empty.")

    return df


# ==================================================
# EVALUATE MODEL
# ==================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    metrics = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    }

    return predictions, metrics


# ==================================================
# TRAIN AND COMPARE MODELS
# ==================================================

def train_model():

    print("\n====================================")
    print("       ESTATEIQ MODEL TRAINING")
    print("====================================")

    # Load data
    df = load_dataset()

    X = df[FEATURES]
    y = df[TARGET]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("\nDataset Shape:", df.shape)
    print("Training Records:", len(X_train))
    print("Testing Records:", len(X_test))

    # ----------------------------------
    # MODEL 1: LINEAR REGRESSION
    # ----------------------------------

    print("\nTraining Linear Regression...")

    linear_model = LinearRegression()

    linear_model.fit(
        X_train,
        y_train
    )

    _, linear_metrics = evaluate_model(
        linear_model,
        X_test,
        y_test
    )

    # ----------------------------------
    # MODEL 2: RANDOM FOREST
    # ----------------------------------

    print("Training Random Forest...")

    random_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )

    random_model.fit(
        X_train,
        y_train
    )

    _, random_metrics = evaluate_model(
        random_model,
        X_test,
        y_test
    )

    # ----------------------------------
    # MODEL COMPARISON
    # ----------------------------------

    comparison = pd.DataFrame(
        {
            "Linear Regression": linear_metrics,
            "Random Forest": random_metrics
        }
    )

    print("\n====================================")
    print("       MODEL COMPARISON")
    print("====================================")

    print(comparison.round(4))

    # ----------------------------------
    # SELECT BEST MODEL
    # ----------------------------------

    if (
        random_metrics["MAE"] < linear_metrics["MAE"]
        or (
            np.isclose(
                random_metrics["MAE"],
                linear_metrics["MAE"]
            )
            and random_metrics["RMSE"] < linear_metrics["RMSE"]
        )
    ):

        best_model = random_model
        best_name = "Random Forest"

    else:

        best_model = linear_model
        best_name = "Linear Regression"

    print("\nBEST MODEL:", best_name)

    # ----------------------------------
    # SAVE BEST MODEL
    # ----------------------------------

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(best_model, file)

    print("\nBest model saved successfully!")
    print("Model location:", MODEL_PATH)

    # ----------------------------------
    # SAVE COMPARISON CSV
    # ----------------------------------

    comparison.to_csv(
        COMPARISON_PATH,
        index=True
    )

    print("\nComparison CSV saved:", COMPARISON_PATH)

    # ----------------------------------
    # SAVE MODEL METRICS
    # ----------------------------------

    metrics_data = {
        "comparison": comparison,
        "best_model": best_name,
        "dataset_records": len(df),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "features": FEATURES
    }

    with open(METRICS_PATH, "wb") as file:
        pickle.dump(
            metrics_data,
            file
        )

    print("\nMetrics saved:", METRICS_PATH)

    # ----------------------------------
    # FINAL RESULT
    # ----------------------------------

    print("\n====================================")
    print("       TRAINING COMPLETED")
    print("====================================")

    print("Selected Model:", best_name)
    print("MAE:", round(
        comparison.loc["MAE", best_name], 4
    ))
    print("RMSE:", round(
        comparison.loc["RMSE", best_name], 4
    ))
    print("R2 Score:", round(
        comparison.loc["R2 Score", best_name], 4
    ))

    return best_model


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":
    train_model()
