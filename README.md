# Applied Statistical Methods Assignment

This project uses two datasets to demonstrate data cleaning and statistical inference:

- **Dubai property rentals:** simple linear regression of annual rent (AED) against apartment area (sq. ft.).
- **Uber and Lyft rides:** a two-sided Wilcoxon rank-sum test comparing ride-price distributions.

The analysis scripts print their calculations, hypothesis-test results, and conclusions, then save plots in `results/`.

## Project structure

```text
data/
  dubai_properties.csv
  dubai_properties_cleaned.csv
  rideshare.csv
  rideshare_cleaned.csv
scripts/
  clean_dataset.py
  simple_linear_regression.py
  wilcoxon_rank_sum.py
results/                   # generated plots and saved analysis outputs
```

## Requirements

Python 3.9 or newer is recommended. Install the libraries used by the scripts:

```bash
python -m pip install numpy pandas scipy matplotlib
```

## Run the analyses

Run commands from the project root:

```bash
python scripts/simple_linear_regression.py
python scripts/wilcoxon_rank_sum.py
```

The regression script reads `data/dubai_properties_cleaned.csv` and writes `results/simple_linear_regression.png`. The rideshare script reads `data/rideshare_cleaned.csv` and writes `results/wilcoxon_rank_sum.png`. Both scripts display the plot after saving it; close the plot window to finish the command.

The regression tests whether the slope relating area to rent is zero, using a two-sided t-test at α = 0.05, and reports the fitted line, R², correlation, p-value, confidence interval, and conclusion.

The rideshare analysis compares Uber and Lyft prices with a two-sided Wilcoxon rank-sum test at α = 0.05. It draws a reproducible sample of 300 valid prices, allocated proportionally between the two cab types (random state 42), applies a tie correction and continuity correction, and reports the test decision and group medians.

## Clean a CSV

The cleaner removes exact duplicate rows, applies the configured filters, converts configured numeric columns, drops rows with invalid or non-positive numeric values, and saves `<input-name>_cleaned.csv` beside the input file.

Pass the input CSV path explicitly:

```bash
python scripts/clean_dataset.py data/rideshare.csv
```

The filter and column settings are defined near the top of `scripts/clean_dataset.py`; update them to match the dataset before cleaning. The script's built-in defaults currently describe a Back Bay-to-North End UberX/Lyft subset and may need adjustment for the supplied `rideshare.csv`. The cleaned datasets already in `data/` are the inputs used by the analysis scripts.

## Data

The analysis expects the cleaned property data to contain `Area_in_sqft` and `Rent`. The rideshare data must contain `cab_type` and `price`; the cleaner configuration also expects the fields listed in its `KEEP_COLUMNS` setting. Keep the cleaned CSV files in `data/` so the analysis scripts can find them.
