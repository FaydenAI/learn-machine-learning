import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from baselines import baselines
from config import DATA, SEED, TABLES


def piles(table):
    """Where the training pile and the test pile of a table are kept."""
    return DATA / f"{table.name}-train.csv", DATA / f"{table.name}-test.csv"


def split_once(table, test_share=0.2):
    rows = pd.read_csv(table.csv)
    # TODO(step 1.2): deal test_share of the rows into a test pile, the share of yes kept, and save both piles
    raise NotImplementedError("step 1.2")


def load(path, table):
    """The inputs, the label (1 for yes, 0 for no) and the columns the card checks by group."""
    rows = pd.read_csv(path)
    # TODO(step 1.3): the inputs without the label and the kept-out columns, the label as 1 and 0, and the groups
    raise NotImplementedError("step 1.3")


def main():
    parser = argparse.ArgumentParser(description="Split a table once, and score two baselines on its training pile.")
    parser.add_argument("--table", default="clients", choices=TABLES)
    table = TABLES[parser.parse_args().table]

    train, test = split_once(table)
    print(f"training pile {len(train):,} rows, test pile {len(test):,} rows, closed until evaluate.py")
    X, y, _ = load(piles(table)[0], table)
    print(f"yes in the training pile: {y.mean():.1%}")
    print()
    for name, baseline in baselines(table).items():
        picked = baseline.fit(X, y).predict(X)
        print(f"{name:20}  right {accuracy_score(y, picked):.1%}   finds {recall_score(y, picked):.1%} of the yeses"
              f"   precision {precision_score(y, picked, zero_division=0):.1%}")


if __name__ == "__main__":
    main()
