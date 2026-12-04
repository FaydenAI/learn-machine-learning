import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier


class Rule(ClassifierMixin, BaseEstimator):
    """A rule written by hand, as a model: it learns nothing, and says yes wherever the rule holds."""

    def __init__(self, rule):
        self.rule = rule

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        # TODO(step 1.4): a chance of 1 where the rule holds and 0 where it does not, a column for no and one for yes
        raise NotImplementedError("step 1.4")

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def baselines(table):
    """The two answers a model has to beat: the most common answer, and the table's rule by hand."""
    return {
        "most common answer": DummyClassifier(strategy="most_frequent"),
        "rule by hand": Rule(table.rule),
    }
