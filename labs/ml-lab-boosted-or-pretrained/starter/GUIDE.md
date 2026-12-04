# Guide: Boosted trees or a pretrained model?

Build it one step at a time. Each step names the file you write and the test that tells you it works. Commit when a step's test passes.

## Part 1: Boosted trees or a pretrained model?

You will watch boosted trees stop early on the bank's calls, then race TabICL against boosted trees tuned on folds at 1,000, 5,000 and 10,000 calls, with the seconds each takes, and catch a pretrained model leaking.

### Step 1.1: The calls, and the seal

`fetch.py` downloads the bank's calls from UCI, once, into `data/`. `calls.py` reads them as the videos did: the twelve columns known before a call, with the words as categories, which boosted trees and TabICL both read as they are. It seals 1,000 calls away, which this lab never opens. Every model is scored on 1,000 validation calls, and every table is drawn from the other 39,188. The video scored on 5,000: 1,000 keeps TabICL quick on a laptop.

```bash
uv run python fetch.py
uv run pytest tests/test_setup.py
```

Test: `uv run pytest tests/test_setup.py`

### Step 1.2: Stop early

Open `boosted.py` and write `boosted(stop)`: boosted trees that may grow up to 1,000 trees, with early stopping on when `stop` is `True`, and `random_state=0`. Then run the file. It grows both kinds on a table of 5,000 calls, and scores each by the area under the ROC curve, on its own calls and on the validation calls. Stopped early, they keep 26 trees. Never stopped, they score 0.999 on their own calls and 0.650 on the new ones.

```bash
uv run python boosted.py
```

Build: `boosted.py`

Test: `uv run pytest tests/test_boosted.py`

<details>
<summary>Hint</summary>

`HistGradientBoostingClassifier` takes `early_stopping` and `max_iter`. Hand `stop` straight to `early_stopping`.

</details>

### Step 1.3: The race

Open `race.py`. `pretrained()` makes TabICL, and `tuned_trees()` makes boosted trees tuned on five folds. Write `race`: it fits the model on the table, scores it on the validation calls, and gives back the score, the seconds to fit and the seconds to predict, each timed apart. Run it on 1,000 calls, then on 5,000. The first run downloads TabICL's weights.

```bash
uv run python race.py 1000
uv run python race.py 5000
```

Build: `race.py`

Test: `uv run pytest tests/test_race.py`

<details>
<summary>Hint</summary>

Read `time.perf_counter()` before the fit, after it, and after the prediction. `auc` in `calls.py` gives the score.

</details>

### Step 1.4: A score too good to be true

At 1,000 calls TabICL wins without training, and its fit takes under a second: it only keeps the rows. Predicting takes seconds, since it reads them all. At 5,000 the tuned trees catch up. Now `--leak` puts the validation calls into the table, answers and all. TabICL jumps to 0.844, and the tuned trees to 0.804. Neither got better: each read the answers it is scored on.

```bash
uv run python race.py 1000 --leak
```

### Step 1.5: Ten thousand calls

On your own now. Open `sizes.py` and write `race_sizes`. For each size, draw a table with `draw`, then race a new model of each kind on it. Give back one dict for each size and each model, with its `size`, `model`, `score`, `fit` and `predict`. `models` maps a name to the function that makes that model. Then run the file: it takes a few minutes. Which wins at 10,000 calls, and what does each answer cost?

```bash
uv run python sizes.py
```

Build: `sizes.py`

Test: `uv run pytest tests/test_sizes.py`

<details>
<summary>Hint</summary>

Two loops, the sizes outside and the models inside. Call `make()` for each race, so no model carries one table's fit into the next.

</details>

When this part runs: After step 3, `uv run python race.py 1000` prints each model's area under the ROC curve on the validation calls. What does TabICL score? The project's page checks your answer.
