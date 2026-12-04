"""A pretrained table model against boosted trees tuned on folds, on one table of the bank's calls."""
import argparse
import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from tabicl import TabICLClassifier

from calls import auc, draw, load_calls, split

GRID = {"learning_rate": [0.03, 0.1, 0.3], "max_leaf_nodes": [3, 7, 15, 31], "min_samples_leaf": [5, 20, 50]}


def pretrained():
    # On the CPU, so every laptop runs the same model. TabICL reads the table eight ways and averages
    # them: two at a time keeps the memory down on a big table, and changes no chance.
    return TabICLClassifier(device="cpu", batch_size=2, random_state=0)


def tuned_trees():
    trees = HistGradientBoostingClassifier(early_stopping=True, max_iter=1000, random_state=0)
    return GridSearchCV(trees, GRID, scoring="roc_auc", cv=5)


def race(model, X_table, y_table, X_val, y_val):
    """The area under the ROC curve on the validation calls, the seconds to fit, and the seconds to predict."""
    start = time.perf_counter()
    model.fit(X_table, y_table)
    fitted = time.perf_counter()
    score = auc(model, X_val, y_val)
    return score, fitted - start, time.perf_counter() - fitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, help="how many calls the table holds")
    parser.add_argument("--leak", action="store_true", help="put the validation calls into the table too")
    args = parser.parse_args()
    pool, y_pool, X_val, y_val = split(*load_calls())
    X_table, y_table = draw(pool, y_pool, args.size)
    if args.leak:
        X_table, y_table = pd.concat([X_table, X_val]), pd.concat([y_table, y_val])
    print(f"a table of {len(X_table):,} calls, scored on {len(X_val):,} validation calls")
    for name, model in (("TabICL", pretrained()), ("tuned trees", tuned_trees())):
        score, fit_seconds, predict_seconds = race(model, X_table, y_table, X_val, y_val)
        print(f"{name:12} {score:.3f}   fit {fit_seconds:5.1f} s   predict {predict_seconds:5.2f} s")


if __name__ == "__main__":
    main()
