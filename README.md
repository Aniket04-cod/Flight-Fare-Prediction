# Flight Fare Prediction

Predicts Indian domestic flight fares from airline, route, timing, stops, cabin
class and how far ahead the ticket is booked. Every prediction comes with an
**80% price range**. Behind it is a leakage-free model benchmark, MLflow
tracking, and a validated FastAPI service.

<p>
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/scikit--learn%20%7C%20XGBoost%20%7C%20LightGBM-models-f7931e" alt="Models">
  <img src="https://img.shields.io/badge/MLflow-tracking-0194e2" alt="MLflow">
  <img src="https://img.shields.io/badge/FastAPI-serving-009688" alt="FastAPI">
  <img src="https://img.shields.io/badge/tests-29%20passing-16a34a" alt="Tests">
</p>

```console
$ curl -s localhost:8080/predict -H 'content-type: application/json' -d '{
    "airline": "Vistara", "source_city": "Delhi", "destination_city": "Mumbai",
    "departure_time": "Morning", "arrival_time": "Afternoon", "stops": "zero",
    "class": "Economy", "duration": 2.25, "days_left": 14 }'
{"price":5959.17,"low":5636.71,"high":5995.64,"currency":"INR","model_version":"20261203-202456"}
```

## Results

Trained on the 300,153-row [Kaggle flight price dataset](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction).
Full report: [`reports/benchmark.md`](reports/benchmark.md), regenerated on every training run.

**Model selection** used 3-fold cross-validation on the training split only:

| Model | CV MAE | CV RMSE | CV R² |
|---|---|---|---|
| **Random Forest (selected)** | **₹1,172** | ₹2,747 | 0.9853 |
| XGBoost (log target) | ₹1,290 | ₹2,667 | 0.9862 |
| LightGBM (log target) | ₹1,540 | ₹3,004 | 0.9825 |
| HistGradientBoosting (log target) | ₹1,658 | ₹3,185 | 0.9803 |
| Ridge, one-hot (log target) | ₹4,572 | ₹7,773 | 0.8826 |

**The held-out test set** was scored once, after the model was chosen:

| Metric | Random 80/20 split | Unseen flight numbers* |
|---|---|---|
| MAE | ₹1,097 | ₹3,035 |
| MAPE | 7.2% | 18.6% |
| R² | 0.9861 | 0.9386 |
| 80% interval coverage | 79.5% | |

\*The dataset has many rows per flight (one per booking lead time), so a
random split lets the model partly *memorise* a flight's price level. The
grouped split holds out 313 flight numbers entirely. It's the more honest
estimate for a new schedule, and the gap between the two columns is the
point of reporting both.

Selection is by MAE, which is error in rupees and what a user notices.
XGBoost has a slightly better RMSE and R², so if large errors mattered more
than typical ones, it would be the right choice.

## What changed from the original project

| | Original | Now |
|---|---|---|
| Model selection | Best R² **on the test set**, then that same score reported | K-fold CV on train; the test set is scored once |
| Train/test split | Ingestion returned `(test, train)`; callers unpacked `(train, test)`, so models trained on 20% of the data | Stratified 80/20, plus a flight-grouped split |
| Target | Raw price | log(price) for linear and boosted models; fares are heavily right-skewed |
| Encoding | Ordinal + MinMax for every model, which gives a fake order to airlines and cities | One-hot for linear models, ordinal for trees; both accept **unseen categories** (previously a crash) |
| Models | Linear, DT, RF | + HistGradientBoosting, XGBoost, LightGBM |
| Uncertainty | None | 10th/90th percentile LightGBM models, with coverage measured |
| Tracking | Hard-wired to the original author's DagsHub | `MLFLOW_TRACKING_URI` (local SQLite by default); a nested run per candidate |
| Serving | Flask `debug=True`, no validation, two pickles loaded per request, fares shown in **$** | FastAPI: Pydantic validation (422 on bad input), batch endpoint, model loaded once, ₹ with a range |
| Portability | Windows-only data path; `class`/`classs` column mismatch (KeyError) | pathlib + env config; schema validation before training |
| Repo hygiene | `mlruns/`, `logs/`, `__pycache__` committed; empty CI workflow | Ignored; CI runs ruff + pytest |
| Docker | Python 3.8 (end-of-life), full dev dependencies | Python 3.11 slim, serving-only dependencies, non-root, healthcheck |

**Measured on the same test split, the original approach and this one
are practically tied on point accuracy.** The original Random Forest has a
slightly lower MAE (₹1,081 vs ₹1,097); this pipeline has a lower RMSE
(₹2,682 vs ₹2,761) and a higher R² (0.9861 vs 0.9852). The improvement is not a
better headline score. It's that the score can now be trusted (it wasn't
used to choose the model), it's broken down by cabin class and by unseen
flights, and every prediction comes with a calibrated range.

## Quick start

```bash
git clone https://github.com/Aniket04-cod/Flight-Fare-Prediction.git
cd Flight-Fare-Prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python scripts/get_data.py          # Kaggle CLI, or: --file path/to/Clean_Dataset.csv
python -m src.FlightPricePrediction.pipeline.Training_pipeline      # ~12 min on 4 cores
uvicorn app:app --port 8080         # http://localhost:8080 (form) and /docs (API)
```

Add `--quick --sample 30000` for a training run that takes seconds. With
DVC, `dvc repro` runs the same stage.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db    # compare runs
docker build -t flight-fare . && docker run -p 8080:8080 flight-fare
```

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/predict` | One flight: `price`, `low`, `high` (80% range), `currency`, `model_version` |
| `POST` | `/predict/batch` | Up to 1,000 flights |
| `GET` | `/model` | Selected model, test metrics, interval coverage, data checksum |
| `GET` | `/health` | Liveness, and whether a model is loaded |
| `GET` | `/` | The HTML form |
| `GET` | `/docs` | OpenAPI UI |

Categories are validated as enums, `duration` must be in (0, 50] hours,
`days_left` in [1, 60], and the source city must differ from the
destination. Invalid input returns a 422 with the reason.

## How training works

```
data.csv ─► validate schema ─► stratified 80/20 split
                                  │
             train ──► 3-fold CV × 5 candidates ──► pick lowest MAE ──► refit
                                                                         │
             test  ◄── scored once ◄─────────────────────────────────────┘
             grouped-by-flight split ──► refit + score on unseen flights
             quantile models (p10, p90) ──► 80% interval + coverage
             original approach ──► baseline on the same split
                                  │
        Artifacts/model_bundle.joblib  ·  reports/benchmark.{md,json}  ·  MLflow runs
```

## Project layout

```
app.py                                  FastAPI service + HTML form
scripts/get_data.py                     download + validate the dataset
src/FlightPricePrediction/
  config.py                             paths and settings (env-overridable)
  schema.py                             dataset validation
  api_schema.py                         request/response models
  components/Data_ingestion.py          load + split
  components/Data_transformation.py     one-hot / ordinal preprocessors
  components/Model_trainer.py           candidates, CV, quantile models
  components/Model_evaluation.py        metrics, grouped split, MLflow, report
  pipeline/Training_pipeline.py         end-to-end training CLI
  pipeline/Prediction_pipeline.py       cached bundle, prediction with range
reports/benchmark.md                    latest benchmark
tests/                                  synthetic-data tests (no dataset needed)
```

## Testing

```bash
pytest          # 29 tests, ~10 s, synthetic data, no network
ruff check .
```

## Acknowledgements

Based on [Flight Fare Prediction](https://github.com/KalyanMurapaka45/Flight-Fare-Prediction)
by Hema Kalyan Murapaka. This fork reworks model selection and evaluation,
adds gradient-boosted models, prediction intervals, the FastAPI service, the
tests and CI, and fixes the bugs listed above. Dataset:
[Flight Price Prediction](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction)
by Shubham Bathwal on Kaggle.

Licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).
