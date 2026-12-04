import argparse

import joblib
from sklearn.pipeline import Pipeline

from baselines import baselines
from card import by_group, pushes, score, top_inputs, write_card
from config import MODELS, REPORTS, SEED, TABLES
from data import load, piles


def main():
    parser = argparse.ArgumentParser(description="Open the test pile once, score the saved model on it, and write its card.")
    parser.add_argument("--table", default="clients", choices=TABLES)
    table = TABLES[parser.parse_args().table]

    saved = joblib.load(MODELS / f"{table.name}.joblib")
    model = saved["model"]
    train_path, test_path = piles(table)
    X_train, y_train, _ = load(train_path, table)
    X, y, groups = load(test_path, table)

    scores = {saved["name"]: score(model, X, y, table)}
    for name, baseline in baselines(table).items():
        scores[name] = score(baseline.fit(X_train, y_train), X, y, table)
    picked = model.predict(X) == 1
    by = {column: by_group(y, picked, groups[column]) for column in groups}
    leans_on = top_inputs(model, X, y)
    client = None
    if isinstance(model.estimator_, Pipeline):
        chances = model.predict_proba(X)[:, 1]
        surest = X.iloc[[chances.argmax()]]
        push, base = pushes(model.estimator_, X_train.sample(100, random_state=SEED), surest)
        client = (surest, push, base, float(chances.max()))

    path = REPORTS / f"{table.name}-card.md"
    write_card(path, table, saved, scores, by, leans_on, client)
    print(f"The test pile, {len(X):,} rows, opened once:")
    for name, numbers in scores.items():
        print(f"{name:20}  area {numbers['area under the ROC curve']:.3f}   picked {numbers['picked']:.1%}"
              f"   precision {numbers['precision']:.1%}   recall {numbers['recall']:.1%}   cost a row {numbers['cost a row']:.3f}")
    print(f"card written to {path}")


if __name__ == "__main__":
    main()
