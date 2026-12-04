"""Boosted trees on a table of 5,000 calls: stopped early, and never stopped."""
from sklearn.ensemble import HistGradientBoostingClassifier

from calls import auc, draw, load_calls, split


def boosted(stop):
    """Boosted trees that may grow up to 1,000 trees, and with `stop`, stop early."""
    # TODO(step 2): up to 1,000 trees, early stopping on only when `stop` is True, and random_state=0
    raise NotImplementedError("step 2")


def main():
    pool, y_pool, X_val, y_val = split(*load_calls())
    X_table, y_table = draw(pool, y_pool, 5000)
    for stop in (True, False):
        model = boosted(stop).fit(X_table, y_table)
        print(f"stop early {str(stop):5}  {model.n_iter_:>4} trees   "
              f"its own calls {auc(model, X_table, y_table):.3f}   validation calls {auc(model, X_val, y_val):.3f}")


if __name__ == "__main__":
    main()
