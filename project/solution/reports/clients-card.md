# Model card: clients

**Data:** 30,000 credit card clients of a bank in Taiwan, April to September 2005 (UCI, CC BY 4.0).
**Predicts:** whether `default` is `1`.
**Model:** random forest, picked on five folds of the training pile.
**Line:** a chance of 0.17 or more is a yes. It is the cheapest line on the folds, where a missed yes costs 5 and a needless pick costs 1.
**Never shown:** id, sex, age_band.

## The race, on five folds of the training pile

| | average | spread |
|---|---|---|
| most common answer | 0.5 | 0.0 |
| rule by hand | 0.685 | 0.006 |
| logistic regression | 0.726 | 0.007 |
| random forest | 0.783 | 0.005 |
| boosted trees | 0.78 | 0.006 |

## On the test pile, opened once

| | area under the ROC curve | picked | precision | recall | cost a row |
|---|---|---|---|---|---|
| random forest | 0.785 | 0.447 | 0.37 | 0.748 | 0.561 |
| most common answer | 0.5 | 0.0 | 0.0 | 0.0 | 1.106 |
| rule by hand | 0.689 | 0.224 | 0.512 | 0.518 | 0.642 |

## By sex

| | rows | yes | picked | recall | precision | false alarms |
|---|---|---|---|---|---|---|
| female | 3564 | 0.207 | 0.433 | 0.755 | 0.361 | 0.349 |
| male | 2436 | 0.242 | 0.468 | 0.739 | 0.382 | 0.382 |

## By age_band

| | rows | yes | picked | recall | precision | false alarms |
|---|---|---|---|---|---|---|
| 18 to 29 | 1933 | 0.215 | 0.466 | 0.766 | 0.353 | 0.384 |
| 30 to 39 | 2227 | 0.21 | 0.4 | 0.712 | 0.374 | 0.317 |
| 40 to 49 | 1276 | 0.222 | 0.463 | 0.735 | 0.352 | 0.386 |
| 50 and over | 564 | 0.285 | 0.532 | 0.826 | 0.443 | 0.414 |

## What it leans on

How much the area under the ROC curve falls when one input is shuffled.

| | fall |
|---|---|
| late_sep | 0.073 |
| credit_limit | 0.015 |
| late_aug | 0.015 |
| bill_sep | 0.011 |
| paid_sep | 0.01 |

## One row, explained

The row of the test pile with the highest chance. An average row's chance is 0.27, and this row's is 0.90. The five inputs that push it the most, by SHAP (a word's column is 1 when the row has that word):

| | its value | push |
|---|---|---|
| late_sep | 2 | 0.209 |
| late_aug | 2 | 0.094 |
| late_jun | 2 | 0.052 |
| late_may | 2 | 0.047 |
| late_jul | 2 | 0.042 |
