import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import MetricFrame, count, false_positive_rate, selection_rate
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from config import SEED
from line import cost


def score(model, X, y, table):
    """How a model does on rows it never saw: the area, its picks at its line, and what its mistakes cost."""
    chances = model.predict_proba(X)[:, 1]
    picked = model.predict(X) == 1
    return {
        "area under the ROC curve": roc_auc_score(y, chances),
        "picked": picked.mean(),
        "precision": precision_score(y, picked, zero_division=0),
        "recall": recall_score(y, picked),
        "cost a row": cost(y, picked, table) / len(y),
    }


def yes_share(y_true, y_pred):
    return np.mean(y_true)


def by_group(y, picked, group):
    """The same counts, for each group on its own."""
    metrics = {"rows": count, "yes": yes_share, "picked": selection_rate, "recall": recall_score,
               "precision": precision_score, "false alarms": false_positive_rate}
    return MetricFrame(metrics=metrics, y_true=y, y_pred=picked, sensitive_features=group).by_group


def top_inputs(model, X, y, n=5):
    """What the model leans on: how much its area falls when one input is shuffled."""
    falls = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=5, random_state=SEED)
    return pd.Series(falls.importances_mean, index=X.columns).nlargest(n)


def pushes(pipeline, background, row):
    """How much each prepared input pushes one row's chance away from the chance of an average row."""
    # SHAP's masker takes numbers only, so it works after the preparation, where every word is a column.
    prep, model = pipeline[:-1], pipeline[-1]
    chance = lambda rows: model.predict_proba(rows)[:, 1]
    explainer = shap.Explainer(chance, shap.maskers.Independent(prep.transform(background), max_samples=100), seed=SEED)
    explained = explainer(prep.transform(row))
    return pd.Series(explained.values[0], index=prep.get_feature_names_out()), float(explained.base_values[0])


def value_of(row, name):
    """A row's value in one prepared column: its own number, or 1 and 0 for one of its words."""
    if name in row:
        return row[name]
    column = next(column for column in row.index if name.startswith(f"{column}_"))
    return int(row[column] == name[len(column) + 1:])


def table_of(frame, digits=3):
    frame = frame.round(digits).astype(object)
    lines = ["| | " + " | ".join(map(str, frame.columns)) + " |", "|---" * (len(frame.columns) + 1) + "|"]
    lines += ["| " + " | ".join(map(str, [index, *row])) + " |" for index, row in zip(frame.index, frame.to_numpy())]
    return "\n".join(lines)


def write_card(path, table, saved, scores, groups, leans_on, client):
    """The model's card: what it predicts, how it was chosen, how good it is, for whom, and on what it leans."""
    lines = [
        f"# Model card: {table.name}",
        "",
        f"**Data:** {table.about}",
        f"**Predicts:** whether `{table.label}` is `{table.yes}`.",
        f"**Model:** {saved['name']}, picked on five folds of the training pile.",
        f"**Line:** a chance of {saved['line']:.2f} or more is a yes. It is the cheapest line on the folds, "
        f"where a missed yes costs {table.cost_miss:g} and a needless pick costs {table.cost_false_alarm:g}.",
        f"**Never shown:** {', '.join(table.kept_out) or 'nothing kept out'}.",
        "",
        "## The race, on five folds of the training pile",
        "",
        table_of(saved["board"]),
        "",
        "## On the test pile, opened once",
        "",
        table_of(pd.DataFrame(scores).T),
        "",
    ]
    for name, frame in groups.items():
        lines += [f"## By {name}", "", table_of(frame.astype({"rows": int})), ""]
    lines += ["## What it leans on", "", "How much the area under the ROC curve falls when one input is shuffled.", "",
              table_of(leans_on.to_frame("fall")), ""]
    if client:
        row, push, base, chance = client
        biggest = push.reindex(push.abs().sort_values(ascending=False).index).head(5).to_frame("push")
        biggest.insert(0, "its value", [value_of(row.iloc[0], name) for name in biggest.index])
        lines += ["## One row, explained", "",
                  f"The row of the test pile with the highest chance. An average row's chance is {base:.2f}, and this "
                  f"row's is {chance:.2f}. The five inputs that push it the most, by SHAP (a word's column is 1 "
                  "when the row has that word):", "",
                  table_of(biggest), ""]
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
