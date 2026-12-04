"""The race at three sizes of table: where the tuned trees catch up, and what each model's answers cost."""
import pandas as pd

from calls import draw, load_calls, split
from race import pretrained, race, tuned_trees

SIZES = [1000, 5000, 10000]


def race_sizes(sizes, models, pool, y_pool, X_val, y_val):
    """One row for each size and each model: the size, the model's name, its score, its seconds to fit and to predict."""
    rows = []
    for size in sizes:
        X_table, y_table = draw(pool, y_pool, size)
        for name, make in models.items():
            score, fit_seconds, predict_seconds = race(make(), X_table, y_table, X_val, y_val)
            rows.append({"size": size, "model": name, "score": score, "fit": fit_seconds, "predict": predict_seconds})
    return rows


def main():
    pool, y_pool, X_val, y_val = split(*load_calls())
    models = {"TabICL": pretrained, "tuned trees": tuned_trees}
    rows = race_sizes(SIZES, models, pool, y_pool, X_val, y_val)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
