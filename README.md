# Ohio COVID-19 Data Analysis and Short-Term Case Prediction

## Project Overview

This project analyzes Ohio COVID-19 data using Python. It provides a
workflow for loading and preparing the dataset, exploring trends in
reported COVID-19 activity, visualizing important patterns, and applying
machine-learning methods to make short-term case predictions. The project is intended to demonstrate a complete data-analysis
workflow, from raw data processing through model evaluation and
prediction.

## Project Objectives

-   Load and inspect the Ohio COVID-19 dataset.
-   Clean and preprocess the data for analysis.
-   Explore COVID-19 trends over time using descriptive statistics and
    visualizations.
-   Identify patterns in reported cases and other available health
    indicators.
-   Train and compare predictive models.
-   Evaluate model performance using appropriate regression metrics.
-   Generate short-term predictions, including a seven-day forecast.

## Dataset

Place the input CSV file at:

``` text
data/raw/ohio.csv
```

The application expects this path by default. The dataset contains
date-based Ohio COVID-19 information. Depending on the supplied dataset
version, available fields may include reported case counts, counties
reporting cases, hospitalizations, deaths, ICU information, age-related
fields, sex-related fields, and county-level data. The program reads the CSV file during preprocessing. Make sure the file
exists at the expected location before running the project.

## Project Structure

``` text
ohio-covid-prediction/
│
├── data/
│   └── raw/
│       └── ohio.csv
│
├── src/
│   ├── config.py
│   └── ...
│
├── main.py
├── requirements.txt
├── README.md
└── ...
```

The exact contents of `src/` and any output folders may vary as the
project develops.

## Technologies Used

-   **Python** --- main programming language
-   **Pandas** --- data loading and manipulation
-   **NumPy** --- numerical operations
-   **Matplotlib / Seaborn** --- data visualization, if included in the
    environment
-   **Scikit-learn** --- machine-learning models and evaluation
-   **Jupyter Notebook** --- optional exploratory analysis

Install the project's actual dependencies from `requirements.txt`; the
list in that file is the authoritative dependency list.

## Machine-Learning Approach

The project compares multiple approaches for short-term case prediction:

1.  **Persistence baseline** --- uses a recent observed value as a
    simple reference prediction.
2.  **Linear Regression** --- models the relationship between input
    features and the target value.
3.  **Random Forest Regressor** --- captures potentially nonlinear
    relationships using an ensemble of decision trees.

The models are evaluated using:

-   **MAE (Mean Absolute Error):** average absolute difference between
    actual and predicted values.
-   **RMSE (Root Mean Squared Error):** gives greater weight to larger
    prediction errors.
-   **R² (Coefficient of Determination):** indicates how well a model
    explains variation in the target values.

Model performance should be interpreted alongside the dataset's time
range, data quality, and limitations. Predictions are estimates for
analysis and learning, not official public-health forecasts.

## Setup and Installation

### 1. Clone or download the project

Open a terminal in the project directory.

### 2. Create a virtual environment

``` bash
python3 -m venv .venv
```

### 3. Activate the virtual environment

**macOS / Linux:**

``` bash
source .venv/bin/activate
```

**Windows (PowerShell):**

``` powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

``` bash
pip install -r requirements.txt
```

### 5. Add the dataset

Make sure the dataset is saved at:

``` text
data/raw/ohio.csv
```

## Running the Project

From the root directory of the project, run:

``` bash
python main.py
```

The application will load the dataset, perform the configured analysis
and preprocessing steps, train and evaluate the configured models, and
produce the outputs implemented in the project.

## Expected Workflow

``` text
Ohio COVID-19 CSV
       |
       v
Load and inspect data
       |
       v
Preprocess and prepare features
       |
       v
Exploratory data analysis
       |
       v
Train prediction models
       |
       v
Evaluate model performance
       |
       v
Generate short-term predictions
```

## Results

Record the results produced by your latest run here. Useful items to
include are:

-   Dataset date range and number of records
-   Important trends observed during exploratory analysis
-   MAE, RMSE, and R² for each model
-   Comparison with the persistence baseline
-   Seven-day prediction results
-   Relevant charts or saved output files

Do not enter example or estimated metric values as actual results. Use
the values printed or saved by your program.

## Limitations

-   Prediction quality depends on the completeness, consistency, and
    date range of the input dataset.
-   Changes in testing, reporting practices, public-health conditions,
    and other external factors may affect COVID-19 trends.
-   Historical patterns do not guarantee future outcomes.
-   This project is an educational data-analysis exercise and should not
    be used as a substitute for official public-health information.

## Future Improvements

-   Add additional explanatory variables when reliable data is
    available.
-   Compare further time-series forecasting methods.
-   Improve handling of missing values and unusual observations.
-   Add visual comparisons of actual and predicted values.
-   Document model results and forecasting limitations in greater
    detail.

## Author

**Nikesh Pakuwal**

## License

Add the license that applies to this project before distributing or
publishing the repository.
