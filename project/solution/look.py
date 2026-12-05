import argparse

import pandas as pd


def first_look(rows, label):
    """Print what to read before a model sees the table: its size, types, ranges, words, gaps, copies and label."""
    print(f"{len(rows):,} rows, {rows.shape[1]} columns")
    print(rows.dtypes.value_counts().to_string())
    numbers = rows.select_dtypes("number")
    if not numbers.empty:
        print(numbers.agg(["min", "max"]).T.to_string())
    for column in rows.columns.difference(numbers.columns):
        print(column, rows[column].value_counts(dropna=False).to_dict())
    gaps = rows.isna().sum()
    print("empty cells:", gaps[gaps > 0].to_dict())
    print("rows that repeat:", rows.duplicated().sum())
    print(rows[label].value_counts(dropna=False).to_string())


def check(rows, label):
    """Stop, with the reason, when the table is not ready for a model."""
    assert rows.shape[1] > 1, "one column: read the file with its separator"
    assert label in rows, f"no column named {label}"
    assert not rows.duplicated().any(), "rows that repeat"
    assert rows[label].notna().all(), "rows with no label"
    assert rows[label].nunique() == 2, "a label that is not two answers"


def main():
    parser = argparse.ArgumentParser(description="Look at a new table, then check it before a model learns from it.")
    parser.add_argument("csv")
    parser.add_argument("--label", required=True, help="the column that says yes or no")
    args = parser.parse_args()
    rows = pd.read_csv(args.csv)
    first_look(rows, args.label)
    check(rows, args.label)
    print("the checks pass")


if __name__ == "__main__":
    main()
