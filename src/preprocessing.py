import pandas as pd


def load_and_clean_data(
    file_path,
    date_column,
    cases_column,
    cumulative=False
):
    # original dataset
    df = pd.read_csv(file_path)

    # required columns
    df = df[["date", "num_cases"]].copy()
    df = df.rename(columns={
        "date": "Date",
        "num_cases": "Cases"
    })

    # columns rename
    df.columns = ["date", "cases"]

    # data types conversion
    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    df["cases"] = pd.to_numeric(
        df["cases"], errors="coerce"
    )

    # remove invalid records
    df = df.dropna()

    # sort records by date
    df = df.sort_values("date")

    # combine records from the same date
    df = df.groupby("date", as_index=False)["cases"].sum()

    if cumulative:
        df["cases"] = df["cases"].diff()
        df = df.dropna()

    df["cases"] = df["cases"].clip(lower=0)

    return df.reset_index(drop=True)
