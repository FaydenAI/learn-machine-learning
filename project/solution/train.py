import argparse

import joblib
from sklearn.model_selection import FixedThresholdClassifier, cross_val_predict

from baselines import baselines
from config import MODELS, TABLES
from data import load, piles
from line import cheapest_line, cost
from models import candidates, folds, pick, race


def main():
    parser = argparse.ArgumentParser(description="Race the models on five folds of the training pile, set the line, save the pick.")
    parser.add_argument("--table", default="clients", choices=TABLES)
    table = TABLES[parser.parse_args().table]

    X, y, _ = load(piles(table)[0], table)
    models = baselines(table) | candidates()
    board = race(models, X, y)
    print(f"Area under the ROC curve on five folds of {len(X):,} rows:")
    print(board.round(3).to_string())
    name = pick(board)
    print(f"picked: {name}")

    # Chances for rows each model never saw, so the line is set without the test pile.
    chances = cross_val_predict(models[name], X, y, cv=folds(), method="predict_proba")[:, 1]
    line = cheapest_line(y, chances, table)
    print(f"cheapest line: {line:.2f}, costing {cost(y, chances >= line, table) / len(y):.3f} a row"
          f" (at one half: {cost(y, chances >= 0.5, table) / len(y):.3f})")

    model = FixedThresholdClassifier(models[name], threshold=line).fit(X, y)
    MODELS.mkdir(exist_ok=True)
    path = MODELS / f"{table.name}.joblib"
    joblib.dump({"model": model, "name": name, "line": line, "board": board}, path)
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
