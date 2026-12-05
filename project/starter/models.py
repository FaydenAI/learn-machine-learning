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
    # TODO(step 2.1): one-hot for the columns of words; the rest filled where empty, flagged, and on one ruler; the columns' own names kept
    raise NotImplementedError("step 2.1")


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
    # TODO(step 2.2): score every model on the same five folds, and give back its average and its spread
    raise NotImplementedError("step 2.2")


def pick(board):
    """The best average, unless a model listed before it is inside the best one's spread: a tie goes to the simpler."""
    # TODO(step 2.3): the best average, or the first model listed that is within the best one's spread
    raise NotImplementedError("step 2.3")
