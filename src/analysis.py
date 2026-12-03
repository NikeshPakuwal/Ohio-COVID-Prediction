import matplotlib.pyplot as plt


def analyze_data(df):
    print("\n========== DATA SUMMARY ==========")

    print(df.describe())

    print("\nTotal records:", len(df))
    print("Total reported cases:", df["cases"].sum())
    print("Average daily cases:", round(df["cases"].mean(), 2))
    print("Maximum daily cases:", df["cases"].max())

    # Daily case visualization
    plt.figure(figsize=(12, 5))

    plt.plot(
        df["date"],
        df["cases"],
        label="Daily COVID-19 Cases"
    )

    plt.title("Daily COVID-19 Cases in Ohio")
    plt.xlabel("Date")
    plt.ylabel("Daily Cases")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(
        "results/figures/daily_cases.png"
    )
    plt.close()

    # Seven-day moving average
    df["7_day_average"] = (
        df["cases"].rolling(window=7).mean()
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        df["date"],
        df["cases"],
        alpha=0.4,
        label="Daily Cases"
    )

    plt.plot(
        df["date"],
        df["7_day_average"],
        label="7-Day Average"
    )

    plt.title("Ohio COVID-19 Cases and Weekly Average")
    plt.xlabel("Date")
    plt.ylabel("Cases")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(
        "results/figures/weekly_average.png"
    )
    plt.close()

    return df
