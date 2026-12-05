import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import SEED


def make_prep():
    """Every column of words becomes one column per word, and every number is filled where empty and goes on one ruler."""
    # The ruler steps over an empty cell, so it goes first and the flag stays 0 or 1. The flag tells the model
    # which numbers were filled in with the column's middle.
    numbers = make_pipeline(StandardScaler(), SimpleImputer(strategy="median", add_indicator=True))
    return make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), make_column_selector(dtype_exclude="number")),
        remainder=numbers,
        verbose_feature_names_out=False,
    )


def candidates():
    """The models in the race, the simplest first, each behind the same preparation."""
    models = {
        "logistic regression": LogisticRegression(max_iter=1000),
        "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=SEED),
        "boosted trees": HistGradientBoostingClassifier(random_state=SEED),
    }
    return {name: make_pipeline(make_prep(), model) for name, model in models.items()}


def folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def race(models, X, y):
    """Each model's area under the ROC curve on the same five folds: the average, and the spread around it."""
    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=folds(), scoring="roc_auc")
        rows.append({"model": name, "average": scores.mean(), "spread": scores.std()})
    return pd.DataFrame(rows).set_index("model")


def pick(board):
    """The best average, unless a model listed before it is inside the best one's spread: a tie goes to the simpler."""
    best = board["average"].idxmax()
    ties = board[board["average"] >= board.loc[best, "average"] - board.loc[best, "spread"]]
    return ties.index[0]
