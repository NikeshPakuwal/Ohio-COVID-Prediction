import numpy as np
import pandas as pd
from src.models import FEATURES


def forecast_next_seven_days(
    df,
    model,
    model_name
):
    history = df["cases"].astype(float).tolist()

    predictions = []

    for day in range(7):

        features = {
            "lag_1": history[-1],
            "lag_2": history[-2],
            "lag_3": history[-3],
            "lag_7": history[-7],
            "lag_14": history[-14],
            "rolling_7": np.mean(history[-7:]),
            "rolling_14": np.mean(history[-14:])
        }

        X_future = pd.DataFrame(
            [features],
            columns=FEATURES
        )

        prediction = max(
            0,
            float(model.predict(X_future)[0])
        )

        predictions.append(prediction)

        # Add predicted value for next iteration
        history.append(prediction)

    dates = pd.date_range(
        start=df["date"].max()
             + pd.Timedelta(days=1),
        periods=7
    )

    forecast = pd.DataFrame({
        "date": dates,
        "predicted_cases": predictions
    })

    forecast.to_csv(
        f"results/metrics/forecast_{model_name}.csv",
        index=False
    )

    print("\n===== SEVEN-DAY FORECAST =====")
    print(forecast.to_string(index=False))

    return forecast
