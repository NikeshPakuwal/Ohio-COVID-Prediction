import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "lag_14",
    "rolling_7",
    "rolling_14"
]


def create_features(df):
    data = df.copy()

    for lag in [1, 2, 3, 7, 14]:
        data[f"lag_{lag}"] = (
            data["cases"].shift(lag)
        )

    data["rolling_7"] = (
        data["cases"].shift(1)
        .rolling(7).mean()
    )

    data["rolling_14"] = (
        data["cases"].shift(1)
        .rolling(14).mean()
    )

    return data.dropna().reset_index(drop=True)


def train_and_evaluate(df):
    data = create_features(df)

    X = data[FEATURES]
    y = data["cases"]

    # Preserve chronological order
    split = int(len(data) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
    }

    results = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = np.maximum(
            model.predict(X_test), 0
        )

        results[name] = {
            "model": model,
            "MAE": mean_absolute_error(
                y_test, predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_test, predictions
                )
            ),
            "R2": r2_score(
                y_test, predictions
            )
        }

    # Persistence baseline
    baseline_predictions = np.maximum(
        X_test["lag_1"].to_numpy(), 0
    )

    results["Persistence Baseline"] = {
        "model": None,
        "MAE": mean_absolute_error(
            y_test, baseline_predictions
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                y_test, baseline_predictions
            )
        ),
        "R2": r2_score(
            y_test, baseline_predictions
        )
    }

    metrics = pd.DataFrame([
        {
            "Model": name,
            "MAE": values["MAE"],
            "RMSE": values["RMSE"],
            "R2": values["R2"]
        }
        for name, values in results.items()
    ])

    metrics.to_csv(
        "results/metrics/model_comparison.csv",
        index=False
    )

    print("\n===== MODEL COMPARISON =====")
    print(metrics.to_string(index=False))

    return results, X_test, y_test
