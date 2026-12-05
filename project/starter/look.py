import argparse

import pandas as pd


def first_look(rows, label):
    """Print what to read before a model sees the table: its size, types, ranges, words, gaps, copies and label."""
    # TODO(step 4.1): the rows and columns, each type, the smallest and largest, the words, the empty cells, the copies, the label
    raise NotImplementedError("step 4.1")


def check(rows, label):
    """Stop, with the reason, when the table is not ready for a model."""
    # TODO(step 4.1): one assert a check, its message the reason it stopped
    raise NotImplementedError("step 4.1")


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
