"""The bank's calls (UCI 222), read the way the course's lessons read them."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

DATA = Path(__file__).parent / "data" / "bank-additional-full.csv"
COLUMNS = ["age", "job", "marital", "education", "default", "housing", "loan", "contact",
           "campaign", "pdays", "previous", "poutcome"]
WORDS = ["job", "marital", "education", "default", "housing", "loan", "contact", "poutcome"]


def load_calls(path=DATA):
    """The twelve columns known before a call, and whether the customer said yes (1) or no (0)."""
    calls = pd.read_csv(path, sep=";")
    X = calls[COLUMNS].copy()
    X[WORDS] = X[WORDS].astype("category")
    return X, (calls["y"] == "yes").astype(int)


def split(X, y, validation=1000, test=1000):
    """The calls the tables are drawn from, and the validation calls. The test calls stay sealed."""
    rest, _, y_rest, _ = train_test_split(X, y, test_size=test, stratify=y, random_state=0)
    pool, X_val, y_pool, y_val = train_test_split(rest, y_rest, test_size=validation, stratify=y_rest, random_state=0)
    return pool, y_pool, X_val, y_val


def draw(pool, y_pool, size, seed=0):
    """A table of `size` calls from the pool, with the pool's share of yes."""
    X_table, _, y_table, _ = train_test_split(pool, y_pool, train_size=size, stratify=y_pool, random_state=seed)
    return X_table, y_table


def auc(model, X, y):
    return roc_auc_score(y, model.predict_proba(X)[:, 1])
