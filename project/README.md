# Will this client miss next month's payment?

You build a model for 30,000 credit card clients that says which of them will miss next month's payment, from the CSV to a model that beats two baselines on five folds, a line set by what each mistake costs, a test pile opened once, and the model saved with its card. Then the same build runs on a table of your own. This is the project of *Machine Learning* on [faydenai.com](https://faydenai.com/learn/machine-learning/ml-first-model).

It takes about 4 hours. You need: your own computer, with uv; about 200 MB of disk for the packages and 3 MB for the data.

## How to do it

Work in `starter/`, one step at a time: `starter/GUIDE.md` has the steps, and each one names the file you write and the test that tells you it works. `solution/` is the finished project: read it when you are stuck, or afterwards, to compare.

```bash
git clone https://github.com/FaydenAI/learn-machine-learning.git
cd learn-machine-learning/project/starter
uv sync
```

| Part | What you build |
|---|---|
| 1. The clients, a closed test pile, and two baselines | A bank in Taiwan wants to call the clients who are about to miss a payment, before they miss it. You have 30,000 of its clients from 2005: each one's credit limit, age and education, and six months of bills, payments and late payments. This part gets the table, splits it once, and scores the two answers every model has to beat. |
| 2. A pipeline, a race on folds, and the line | Now the models. Three of the course's models race on the same five folds of the training pile, each behind the same preparation, with the two baselines beside them. The race picks one, and the line comes from what each mistake costs. `train.py` saves the pick with its line, for part 3. |
| 3. The test pile, opened once, and the model's card | The choice is made. `evaluate.py` loads the saved model, as next month's job would, opens the test pile once and writes the model's card: how good it is against the baselines, how it does for each group, what it leans on, and why it picked one client. |
| 4. A table of your own | This part is yours. Find a table with a column that says yes or no, look at it before anything learns from it, describe it in `config.py`, and run the whole build on it. Only `look.py` has a frame to fill in. `solution/` does it once, on 1,000 credits of a bank in southern Germany from the 1970s. |

Run on Python 3.12, scikit-learn 1.9.1, pandas 3.1.2, fairlearn 0.15.0, shap 0.54.1. Checked on 2026-12-05.
