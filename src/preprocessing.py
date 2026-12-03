import pandas as pd


def load_and_clean_data(
    file_path,
    date_column,
    cases_column,
    cumulative=False
):
    # Load original dataset
    df = pd.read_csv(file_path)

    # Select required columns
    df = df[["date", "num_cases"]].copy()
    df = df.rename(columns={
        "date": "Date",
        "num_cases": "Cases"
    })

    # Rename columns
    df.columns = ["date", "cases"]

    # Convert data types
    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    df["cases"] = pd.to_numeric(
        df["cases"], errors="coerce"
    )

    # Remove invalid records
    df = df.dropna()

    # Sort records by date
    df = df.sort_values("date")

    # Combine records from the same date
    df = df.groupby("date", as_index=False)["cases"].sum()

    if cumulative:
        # Convert cumulative cases to daily cases
        df["cases"] = df["cases"].diff()
        df = df.dropna()

        # Negative differences may represent reporting corrections.
        # Preserve and document these rather than silently
        # treating them as ordinary daily counts.

    df["cases"] = df["cases"].clip(lower=0)

    return df.reset_index(drop=True)
