# Model card: mine

**Data:** 1,000 credits of a bank in southern Germany, 1973 to 1975, bad credits oversampled (UCI, CC BY 4.0).
**Predicts:** whether `credit_risk` is `bad`.
**Model:** logistic regression, picked on five folds of the training pile.
**Line:** a chance of 0.13 or more is a yes. It is the cheapest line on the folds, where a missed yes costs 5 and a needless pick costs 1.
**Never shown:** personal_status_sex, foreign_worker, age_band.

## The race, on five folds of the training pile

| | average | spread |
|---|---|---|
| most common answer | 0.5 | 0.0 |
| rule by hand | 0.545 | 0.019 |
| logistic regression | 0.779 | 0.035 |
| random forest | 0.788 | 0.057 |
| boosted trees | 0.784 | 0.046 |

## On the test pile, opened once

| | area under the ROC curve | picked | precision | recall | cost a row |
|---|---|---|---|---|---|
| logistic regression | 0.759 | 0.7 | 0.379 | 0.883 | 0.61 |
| most common answer | 0.5 | 0.0 | 0.0 | 0.0 | 1.5 |
| rule by hand | 0.611 | 0.245 | 0.49 | 0.4 | 1.025 |

## By age_band

| | rows | yes | picked | recall | precision | false alarms |
|---|---|---|---|---|---|---|
| 18 to 29 | 79 | 0.367 | 0.722 | 0.828 | 0.421 | 0.66 |
| 30 to 39 | 64 | 0.25 | 0.688 | 0.938 | 0.341 | 0.604 |
| 40 to 49 | 34 | 0.265 | 0.735 | 0.889 | 0.32 | 0.68 |
| 50 and over | 23 | 0.261 | 0.609 | 1.0 | 0.429 | 0.471 |

## What it leans on

How much the area under the ROC curve falls when one input is shuffled.

| | fall |
|---|---|
| status | 0.069 |
| purpose | 0.033 |
| credit_history | 0.032 |
| installment_rate | 0.016 |
| amount | 0.012 |

## One row, explained

The row of the test pile with the highest chance. An average row's chance is 0.29, and this row's is 0.94. The five inputs that push it the most, by SHAP (a word's column is 1 when the row has that word):

| | its value | push |
|---|---|---|
| amount | 12169 | 0.133 |
| duration | 48 | 0.131 |
| employment_duration | 1 | 0.081 |
| credit_history_critical account | 1 | 0.081 |
| purpose_other | 1 | 0.075 |
