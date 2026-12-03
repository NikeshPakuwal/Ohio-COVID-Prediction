
import os
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import load_and_clean_data
from src.analysis import analyze_data
from src.models import train_and_evaluate
from src.forecast import forecast_next_seven_days


# =====================================
# PROJECT CONFIGURATION
# =====================================

DATA_FILE = "data/raw/ohio.csv"

# Change these after inspecting your CSV headers
DATE_COLUMN = "Date"
CASES_COLUMN = "Cases"

# True only if the selected column is cumulative
CUMULATIVE = False


def main():

    # Create output directories
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    print("Ohio COVID-19 Analysis System")

    # 1. Load and preprocess data
    df = load_and_clean_data(
        DATA_FILE,
        DATE_COLUMN,
        CASES_COLUMN,
        CUMULATIVE
        
    )

    if len(df) < 30:
        raise ValueError(
            "At least 30 daily observations are needed."
        )

    df.to_csv(
        "data/processed/cleaned_covid.csv",
        index=False
    )

    print("\nData preprocessing completed.")
    print("Records:", len(df))

    # 2. Exploratory data analysis
    df = analyze_data(df)

    # 3. Train and evaluate models
    results, X_test, y_test = train_and_evaluate(df)

    # 4. Select the best ML model based on MAE
    ml_results = {
        name: result
        for name, result in results.items()
        if result["model"] is not None
    }

    best_name = min(
        ml_results,
        key=lambda name: ml_results[name]["MAE"]
    )

    best_model = ml_results[best_name]["model"]

    print("\nSelected model:", best_name)

    # 5. Forecast the next seven days
    forecast = forecast_next_seven_days(
        df,
        best_model,
        best_name.replace(" ", "_").lower()
    )

    # 6. Plot forecast
    plt.figure(figsize=(12, 5))

    plt.plot(
        df["date"].tail(30),
        df["cases"].tail(30),
        label="Historical Cases"
    )

    plt.plot(
        forecast["date"],
        forecast["predicted_cases"],
        marker="o",
        linestyle="--",
        label="Predicted Cases"
    )

    plt.title("Ohio COVID-19 Seven-Day Forecast")
    plt.xlabel("Date")
    plt.ylabel("Daily Cases")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "results/figures/seven_day_forecast.png"
    )

    plt.close()

    print("\nProject execution completed.")
    print("Check the results folder for outputs.")


if __name__ == "__main__":
    main()
