# Model benchmark

Generated 2026-12-03 20:24 UTC on 300,153 rows (train 240,122 / test 60,031, data sha256 `c27377aa4451`).

## Model selection (3-fold CV on the training split only)

| Model | CV MAE | CV RMSE | CV R² | Time |
|---|---|---|---|---|
| random_forest **(selected)** | ₹1,172 ± 5 | ₹2,747 | 0.9853 | 33s |
| xgboost | ₹1,290 ± 4 | ₹2,667 | 0.9862 | 16s |
| lightgbm | ₹1,540 ± 2 | ₹3,004 | 0.9825 | 20s |
| hist_gradient_boosting | ₹1,658 ± 8 | ₹3,185 | 0.9803 | 17s |
| ridge_onehot | ₹4,572 ± 2 | ₹7,773 | 0.8826 | 2s |

## Held-out test set (random_forest, scored once)

| Metric | Random 80/20 holdout | Unseen flight numbers |
|---|---|---|
| MAE | ₹1,097 | ₹3,035 |
| RMSE | ₹2,682 | ₹5,571 |
| MAPE | 7.2% | 18.6% |
| R² | 0.9861 | 0.9386 |

The grouped split holds out 313 flight numbers (54,964 rows) that never appear in training.

## Error by cabin class (random holdout)

| Class | Rows | MAE | MAPE |
|---|---|---|---|
| Business | 18,698 | ₹2,115 | 3.7% |
| Economy | 41,333 | ₹636 | 8.7% |

## Prediction interval

LightGBM quantile models (10th/90th percentile) give each prediction an 80% range. On the test set, **79.5%** of true fares fall inside it (target 80%), with a mean width of ₹6,666.

## Versus the original pipeline (same test split)

| | Original approach | This pipeline |
|---|---|---|
| Model | RandomForestRegressor (original) | random_forest |
| How it was chosen | best R² **on the test set** | 3-fold CV on train only |
| MAE | ₹1,081 | ₹1,097 |
| RMSE | ₹2,761 | ₹2,682 |
| MAPE | 7.0% | 7.2% |
| R² | 0.9852 | 0.9861 |
| Prediction range | no | 80% interval |
| Unseen categories | raises an error | handled |
