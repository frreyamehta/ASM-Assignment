"""
Clean and filter a CSV, then save it as <original_name>_cleaned.csv
in the same folder as the original.

Usage:
    python clean_dataset.py path/to/file.csv
    python clean_dataset.py              (asks for the path)

Requires pandas:  pip install pandas
"""

import sys
from pathlib import Path

import pandas as pd

# =====================================================================
# SETTINGS - edit only this section
# =====================================================================

# Path to your CSV. Leave as "" to pass it on the command line or type it in.
#INPUT_FILE = "data/dubai_properties.csv"
INPUT_FILE = "../data/rideshare_kaggle.csv"

# Keep rows where the column equals one of the listed values.
# Format: "column name": ["value 1", "value 2"]
# Text matching ignores capital letters and extra spaces.
#FILTERS = {
#    "City": ["Dubai"],
#    "Location": ["Jumeirah Lake Towers (JLT)"],
#    "Type": ["Apartment"],
#    "Frequency": ["Yearly"],
#    "Purpose": ["For Rent"],
#    "Furnishing": ["Furnished"],
#}

# Columns that must be numbers greater than 0. Other rows are removed.
#NUMERIC_COLUMNS = ["Rent", "Area_in_sqft"]

# Columns to keep in the cleaned file. Use [] to keep all columns.
#KEEP_COLUMNS = ["Address", "Location", "City", "Type",
#                "Area_in_sqft", "Rent"]

# Remove rows that are exact copies across ALL original columns.
#REMOVE_DUPLICATES = True

# ---------------------------------------------------------------------
# For the Uber and Lyft file, replace the four settings above with these
# (change the source and destination to your chosen route):
#
FILTERS = {
    "name": ["UberX", "Lyft"],
    "source": ["Back Bay"],
    "destination": ["North End"],
    "surge_multiplier": [1],
}

NUMERIC_COLUMNS = ["price", "distance"]

KEEP_COLUMNS = ["id", "datetime", "source", "destination", "cab_type",
                 "name", "price", "distance", "surge_multiplier"]

REMOVE_DUPLICATES = True
# =====================================================================


def normalise(series):
    """Lower-case text with surrounding and repeated spaces removed."""
    return (series.astype(str).str.strip()
            .str.replace(r"\s+", " ", regex=True).str.lower())


def to_number(series):
    """Convert to numbers, allowing thousands separators such as 85,000."""
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce")


def main():
    path_text = (sys.argv[1] if len(sys.argv) > 1
                 else INPUT_FILE or input("Path to the CSV file: "))
    path = Path(path_text.strip().strip("\"'")).expanduser()
    if not path.is_file():
        sys.exit(f"File not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    print(f"Rows in original file: {len(df)}")

    needed = list(FILTERS) + NUMERIC_COLUMNS + KEEP_COLUMNS
    missing = sorted(set(needed) - set(df.columns))
    if missing:
        sys.exit(f"Columns not found: {missing}\n"
                 f"Available columns: {list(df.columns)}")

    if REMOVE_DUPLICATES:
        df = df.drop_duplicates()
        print(f"After removing duplicates: {len(df)}")

    for column, values in FILTERS.items():
        if all(isinstance(v, (int, float)) for v in values):
            mask = to_number(df[column]).isin(values)
        else:
            wanted = normalise(pd.Series(values))
            mask = normalise(df[column]).isin(wanted)

        if not mask.any():
            examples = df[column].dropna().unique()[:15]
            sys.exit(f"No rows match {column} = {values}\n"
                     f"Some values in this column: {list(examples)}")

        df = df[mask]
        print(f"After filtering {column}: {len(df)}")

    df = df.copy()
    for column in NUMERIC_COLUMNS:
        df[column] = to_number(df[column])
        df = df[df[column] > 0]
        print(f"After cleaning {column}: {len(df)}")

    if KEEP_COLUMNS:
        df = df[KEEP_COLUMNS]

    output = path.with_name(f"{path.stem}_cleaned.csv")
    df.to_csv(output, index=False)
    print(f"\nSaved {len(df)} rows to: {output}")


if __name__ == "__main__":
    main()
