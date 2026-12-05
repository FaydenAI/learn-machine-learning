# Guide: Will this client miss next month's payment?

Build it one step at a time. Each step names the file you write and the test that tells you it works. Commit when a step's test passes.

## Part 1: The clients, a closed test pile, and two baselines

A bank in Taiwan wants to call the clients who are about to miss a payment, before they miss it. You have 30,000 of its clients from 2005: each one's credit limit, age and education, and six months of bills, payments and late payments. This part gets the table, splits it once, and scores the two answers every model has to beat.

### Step 1.1: Get the clients, and run the tests

`fetch_data.py` downloads the clients from UCI's repository, names the columns, which the file calls X1 to X23, and writes words for the codes the data's page lists. Run it. Then run the tests. They fail, and that is expected: each step below names the test it makes pass. `uv run` runs a command in the project's environment, so there is nothing to activate.

```bash
uv run python fetch_data.py
uv run pytest
```

```
30,000 clients, 26 columns, saved to data/clients.csv
missed October's payment: 22.1%
FAILED tests/test_baselines.py::test_rule_says_yes_where_it_holds - NotImplem...
...
34 failed, 1 passed, 3 errors in 1.80s
```

Open `data/clients.csv`. `late_sep` back to `late_apr` say how many months late each month's payment was, from September back to April: 0 or less means it was not late. `default` is the label, 1 for a client who missed October's payment.

### Step 1.2: Split once, before anything else

Every choice from here on, the model and the line, is made on the training pile. The test pile stays closed until `evaluate.py` opens it, once, at the end. Finish `split_once`: read the table's CSV, deal a fifth of its rows into the test pile with `train_test_split`, keep the share of yes the same in both piles, use the project's seed, and save both piles where `piles` says.

Build: `data.py`

Test: `uv run pytest tests/test_data.py -k split`

<details>
<summary>Hint</summary>

`stratify=` keeps the share of yes, and `random_state=SEED` deals the same piles every time. `to_csv(path, index=False)` saves a table without its row numbers.

</details>

### Step 1.3: The inputs and the label

Finish `load`. It reads one pile and gives back three things: the inputs, the label as 1 for yes and 0 for no, and the columns the card will check by group. The inputs are every column but the label and the ones `kept_out` names in `config.py`. The id only names a row. Sex is kept out on purpose: the model never sees it, and the card still checks its picks by sex, since other inputs can stand in for it.

Build: `data.py`

Test: `uv run pytest tests/test_data.py -k load`

<details>
<summary>Hint</summary>

`rows[table.label] == table.yes` is True for a yes, and `.astype(int)` makes it 1. `drop(columns=[...])` leaves columns out, and `rows[list(table.groups)]` keeps only the group columns.

</details>

### Step 1.4: A rule by hand, as a model

The first baseline is the most common answer: nobody misses. The second is a rule a person would write: a client late in September is late in October. It copies last month, as the forecast that copied last week did. `Rule` is a model that learns nothing, so it can run on folds like any other. Finish its `predict_proba`: a chance of 1 where the rule holds and 0 where it does not, as two columns, the chance of no and the chance of yes. `X.eval(self.rule)` works out a rule written as text, such as `"late_sep >= 1"`, for every row.

Build: `baselines.py`

Test: `uv run pytest tests/test_baselines.py`

<details>
<summary>Hint</summary>

`.to_numpy(dtype=float)` turns True and False into 1 and 0. `np.column_stack([a, b])` puts two columns side by side.

</details>

### Step 1.5: The two baselines

`data.py` puts the part together. It splits the clients once, then scores both baselines on the training pile.

```bash
uv run python data.py
```

```
training pile 24,000 rows, test pile 6,000 rows, closed until evaluate.py
yes in the training pile: 22.1%

most common answer    right 77.9%   finds 0.0% of the yeses   precision 0.0%
rule by hand          right 77.9%   finds 51.6% of the yeses   precision 50.1%
```

Both are right on 77.9% of the clients, so accuracy cannot tell them apart. Only the rule finds anyone: about half the clients who missed, and half of its picks really miss. That is the score to beat.

When this part runs: The two baselines are right equally often. What share of the clients who missed October's payment does the rule by hand find? The project's page checks your answer.

## Part 2: A pipeline, a race on folds, and the line

Now the models. Three of the course's models race on the same five folds of the training pile, each behind the same preparation, with the two baselines beside them. The race picks one, and the line comes from what each mistake costs. `train.py` saves the pick with its line, for part 3.

### Step 2.1: One preparation for every model

Hand the raw inputs to `LogisticRegression`, and it stops: "could not convert string to float: 'graduate school'". Finish `make_prep`: one column for each word, and one ruler for every number, in one column transformer. `make_column_selector(dtype_exclude="number")` finds the columns of words in any table. A word the training pile never had must become zeros, never an error. The clients have no empty cells, but the table you bring in part 4 may, and an empty number stops logistic regression again: "Input X contains NaN". Fill it with its column's middle and flag it, as the lesson on preparing features did. Pass `verbose_feature_names_out=False` too, so the columns keep their own names, such as `late_sep`, which the card reads.

Build: `models.py`

Test: `uv run pytest tests/test_models.py -k prep`

<details>
<summary>Hint</summary>

`OneHotEncoder(handle_unknown="ignore", sparse_output=False)` makes an unseen word zeros, an empty word a column of its own, and gives plain numbers, which SHAP needs in part 3. `remainder=` takes a pipeline for every other column: `make_pipeline(StandardScaler(), SimpleImputer(strategy="median", add_indicator=True))`. The ruler steps over an empty cell, so it goes first and the flag stays 0 or 1.

</details>

### Step 2.2: The race

`candidates` gives three models, the simplest first, each behind your preparation and each with a guard against bending to its rows: logistic regression with its penalty, a forest whose leaves hold 20 clients or more, and boosted trees, which stop early by themselves on a table this size. The preparation is inside each pipeline, so every fold learns it again from its own training rows, and nothing of the rows that score it leaks in. Finish `race`: each model's area under the ROC curve on the same five folds, as a table with a row a model and two columns, its average and its spread.

Build: `models.py`

Test: `uv run pytest tests/test_models.py -k race`

<details>
<summary>Hint</summary>

`cross_val_score(model, X, y, cv=folds(), scoring="roc_auc")` gives five scores. Their `.std()` is the spread. `pd.DataFrame(rows).set_index("model")` makes the table from a list of dicts.

</details>

### Step 2.3: A tie is not a win

Finish `pick`. Find the model with the best average. Any model listed before it whose average is within the best one's spread ties with it, and a tie goes to the simpler model, the one listed first. The baselines are listed first of all, so a rule that no model beats by more than the spread wins the race.

Build: `models.py`

Test: `uv run pytest tests/test_models.py -k pick`

<details>
<summary>Hint</summary>

`board["average"].idxmax()` names the best. Keep the rows whose average is at least the best average minus its spread. The first of them is the pick.

</details>

### Step 2.4: The cheapest line

A model gives each client a chance, and the line says yes above it. Which line? Say a missed default costs the bank as much as five needless calls. That is a choice, in `config.py`, and you can change it. Finish `cost`: each missed yes costs `table.cost_miss`, and each needless pick costs `table.cost_false_alarm`. Then finish `cheapest_line`: try every line from 0.01 to 0.99, and give back the one whose picks cost the least.

Build: `line.py`

Test: `uv run pytest tests/test_line.py`

<details>
<summary>Hint</summary>

`(y == 1) & ~picked` marks the missed yeses, and `np.sum` counts them. `chances >= line` gives the picks at one line, and `np.argmin` finds the place of the smallest cost.

</details>

### Step 2.5: Train it

`train.py` loads the training pile, runs the race, picks, sets the line and saves the pick. It takes a minute or two.

```bash
uv run python train.py
```

```
Area under the ROC curve on five folds of 24,000 rows:
                     average  spread
model                               
most common answer     0.500   0.000
rule by hand           0.685   0.006
logistic regression    0.726   0.007
random forest          0.783   0.005
boosted trees          0.780   0.006
picked: random forest
cheapest line: 0.17, costing 0.548 a row (at one half: 0.750)
saved to models/clients.joblib
```

Both kinds of trees beat logistic regression, and they tie: the gap between them is inside the spread. The line is set on chances from `cross_val_predict`, each from a model that never saw that client, so the test pile stays closed. `FixedThresholdClassifier` keeps the line inside the model, and joblib saves them as one file.

When this part runs: What is your cheapest line? The project's page checks your answer.

## Part 3: The test pile, opened once, and the model's card

The choice is made. `evaluate.py` loads the saved model, as next month's job would, opens the test pile once and writes the model's card: how good it is against the baselines, how it does for each group, what it leans on, and why it picked one client.

### Step 3.1: A score on rows it never saw

Finish `score`. It gives back five numbers for a model on new rows, in a dict under the names `evaluate.py` reads: `"area under the ROC curve"`, from its chances; and at its line, `"picked"`, the share it picked, `"precision"`, `"recall"`, and `"cost a row"`, what its mistakes cost a row. `model.predict` already uses the line the model carries.

Build: `card.py`

Test: `uv run pytest tests/test_card.py -k score`

<details>
<summary>Hint</summary>

`roc_auc_score` takes the chances. Precision and recall take the picks. `cost` from `line.py`, divided by the number of rows, is the cost a row.

</details>

### Step 3.2: Each group on its own

One score for everyone can hide a gap between groups. Finish `by_group`: the same counts for each group, with fairlearn's `MetricFrame`, as in the lesson on fairness. The counts are written for you in `metrics`: the rows, the share of yes, the share picked, recall, precision and false alarms.

Build: `card.py`

Test: `uv run pytest tests/test_card.py -k group`

<details>
<summary>Hint</summary>

`MetricFrame` takes the metrics, the truth, the picks and the groups as `sensitive_features`. Its `.by_group` is the table.

</details>

### Step 3.3: What it leans on

Finish `top_inputs`: shuffle one input at a time, and see how far the area under the ROC curve falls, with scikit-learn's `permutation_importance`. Give back the `n` inputs with the biggest fall, the biggest first, named by their columns.

Build: `card.py`

Test: `uv run pytest tests/test_card.py -k leans`

<details>
<summary>Hint</summary>

Score it with `"roc_auc"`, five shuffles of each input, and the project's seed. Its `importances_mean` holds one fall for each column, in the order of `X.columns`, and `nlargest(n)` keeps the biggest.

</details>

### Step 3.4: Why this client

A client who is called may ask why. Finish `pushes`, with SHAP, as in the lesson on explaining a model. The pipeline is taken apart for you: SHAP's masker reads numbers only, so it works after the preparation, where every word is a column. Make an explainer for `chance`, with the prepared background rows as the average client. Run it on the prepared row. Give back its pushes as a Series named by the prepared columns, and the average client's chance. The card explains the client the model is surest about.

Build: `card.py`

Test: `uv run pytest tests/test_card.py -k pushes`

<details>
<summary>Hint</summary>

`shap.maskers.Independent` takes the prepared background and `max_samples=100`, and `shap.Explainer` takes `chance`, the masker and the project's seed. The result's `.values[0]` are the pushes and `.base_values[0]` is the average chance. `prep.get_feature_names_out()` names the columns.

</details>

### Step 3.5: Open the test pile

```bash
uv run python evaluate.py
```

```
The test pile, 6,000 rows, opened once:
random forest         area 0.785   picked 44.7%   precision 37.0%   recall 74.8%   cost a row 0.561
most common answer    area 0.500   picked 0.0%   precision 0.0%   recall 0.0%   cost a row 1.106
rule by hand          area 0.689   picked 22.4%   precision 51.2%   recall 51.8%   cost a row 0.642
card written to reports/clients-card.md
```

The area on the test pile, 0.785, is about what the folds said, 0.783, so the choice holds on clients that no choice saw. At its line the model calls 45 clients in 100 and finds three in four of those who miss. Now open `reports/clients-card.md`. By sex the gaps are small. By age, it calls clients of 50 and over the most, and more of them do miss. It leans most on how late September's payment was, and the client it is surest about was two months late in every month.

When this part runs: On the test pile, what does the model's line cost a client? The project's page checks your answer.

## Part 4: A table of your own

This part is yours. Find a table with a column that says yes or no, look at it before anything learns from it, describe it in `config.py`, and run the whole build on it. Only `look.py` has a frame to fill in. `solution/` does it once, on 1,000 credits of a bank in southern Germany from the 1970s.

### Step 4.1: Look before you train

Find a table of 200 rows or more with a column that says yes or no, your own or one whose licence lets you use it. Save it here as a CSV. It may open with no error and still not be ready. Finish `first_look`: the shape, the types, each number's smallest and largest, each other column's words, the empty cells, the copies and the label. Finish `check`: an assert for each way it is not ready, the reason as its message. Run it:

```bash
uv run python look.py my_table.csv --label <its label>
```

Mend the CSV, never the model: drop the copies, write each word one way, and empty a value that can't be true, since `make_prep` fills and flags it. Keep what is rare but true.

Build: `look.py`

Test: `uv run pytest tests/test_look.py`

<details>
<summary>Hint</summary>

`check` stops on a file read as one column, on rows that repeat, and on a label that is empty or not two answers. `select_dtypes("number").agg(["min", "max"])` gives the ranges and `value_counts(dropna=False)` a column's words and gaps. The reason follows a comma: `assert not rows.duplicated().any(), "rows that repeat"`.

</details>

### Step 4.2: Your table

Describe your table as `MY_TABLE` in `config.py`, a `Table` like `CLIENTS`: its name, its file, one line on what it is, its label and the answer that counts as yes. Its rule and its costs come in the next step. Keep out any column that only names a row, any the model must not use, and any it would not have on the day it predicts. Name the columns the card should check by group.

Build: `config.py`

Test: `uv run pytest tests/test_my_table.py -k described`

<details>
<summary>Hint</summary>

Ask of every column what the lesson on leakage asked: on the day the model predicts, would it have this?

</details>

### Step 4.3: Your rule and your costs

Give `MY_TABLE` its rule by hand: the one line a person would try first, written as `X.eval` reads it. Then what each mistake costs on your table, a missed yes and a needless pick. Say why in a comment beside them: they are a choice, and the card prints them.

Build: `config.py`

Test: `uv run pytest tests/test_my_table.py -k rule`

<details>
<summary>Hint</summary>

A word goes in quotes inside the rule, `"status == 'below 0 DM'"`. A rule picks some rows, and not all of them.

</details>

### Step 4.4: The build on your table

Run the three scripts with your table's name in place of `mine`, then read its card beside the clients'.

```bash
uv run python data.py --table mine
uv run python train.py --table mine
uv run python evaluate.py --table mine
```

Did a model beat your rule by hand by more than the spread? Which one, at what line, and is it fair to each group?

When this part runs: `solution/` runs the same build on the 1,000 South German credits, and its card is `solution/reports/mine-card.md`. Which model does its race pick? The project's page checks your answer.
