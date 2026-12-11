# Predicting vehicle CO₂ emissions from design specs

15.561 HW 4: AI-assisted machine learning project.

A gradient-boosted regression model estimates a car's combined tailpipe CO₂ (g/km) from six specs known before testing: make, vehicle class, engine size, cylinders, transmission and fuel type. It is compared with a non-AI lookup table on vehicle models held out of training.

| Approach (held-out test set) | MAE (g/km) | R² | Within ±10% |
|---|---:|---:|---:|
| Lookup table (non-AI) | 16.9 | 0.84 | 78.7% |
| **Gradient boosting (selected)** | **12.6** | **0.90** | **89.4%** |

Full write-up: <https://mrazis-jpg.github.io/vehicle-co2-ml/> (source: `docs/index.html`).

## Data

- Source: Government of Canada, Natural Resources Canada, [Fuel Consumption Ratings](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64) open data, in the 7-model-year compilation on [Kaggle: CO2 Emission by Vehicles](https://www.kaggle.com/datasets/debajyotipodder/co2-emission-by-vehicles).
- File used: `data/CO2_Emissions_Canada.csv` (7,385 rows), downloaded from the public mirror <https://github.com/Kensaroven/CO2_Emission_Prediciton>.
- SHA-256: `e832d820e42066d0946b02a58bce8bc1c7da9684f5724348ade9753b8eabec72`
- Fuel-consumption columns are deliberately **not** used as features: CO₂ is a near-exact multiple of fuel burned, so they would leak the answer. `results/metrics.json → physics_check` shows that a one-line formula on fuel consumption already gets MAE ≈ 2.3 g/km.

## Reproduce

Python 3.10+.

```bash
pip install -r requirements.txt
python src/train_evaluate.py     # ~1 min: CV model selection, test evaluation, figures
python -m pytest -q              # 13 tests (run after training; they load the saved model)
python docs/build_page.py --repo-url https://github.com/mrazis-jpg/vehicle-co2-ml   # regenerates docs/index.html
```

Every number on the webpage is read from `results/metrics.json` by `docs/build_page.py`, so rerunning the two scripts rebuilds the page exactly. Random seeds are fixed (`SEED = 42`).

Outputs:

| File | Contents |
|---|---|
| `results/metrics.json` | Cleaning log, CV and test metrics for all approaches, bootstrap CI, conformal interval and coverage, subgroup errors, worst cases, permutation importance, physics check |
| `results/test_predictions.csv` | Every test row with model and lookup-table predictions and errors |
| `results/fig*.png` | The four figures on the webpage |
| `models/model.joblib` | The trained pipeline, plus the makes and classes seen in training |

## Score your own vehicles

```bash
python src/predict.py --make TOYOTA --vehicle-class "SUV - SMALL" --engine-l 2.5 \
    --cylinders 4 --transmission AV --fuel-type X
python src/predict.py --csv my_fleet.csv
```

Fuel codes: `X` regular gasoline, `Z` premium gasoline, `D` diesel, `E` E85. Transmission codes: `A` automatic, `AM` automated manual, `AS` automatic with select shift, `AV` CVT, `M` manual, followed by the number of gears (e.g. `AS8`).

Invalid inputs (missing fields, out-of-range engine or cylinders, unknown fuel or transmission codes) return a clear error and exit code 1. Unseen makes or classes still get a prediction, with a warning. In CSV mode, bad rows are reported individually and the rest are scored.

## Method in brief

1. **Clean:** drop 1,103 exact duplicates and the single natural-gas vehicle; split transmission codes into type and gear count → 6,281 rows.
2. **Split:** 80/20 by make + model (`GroupShuffleSplit`), so no trim of a test model is seen in training.
3. **Select:** 5-fold `GroupKFold` CV on the training set compares a lookup table, ridge regression, random forest and gradient boosting; lowest CV MAE wins.
4. **Evaluate once on test:** MAE, RMSE, R², MAPE, % within ±10%, a bootstrap 95% CI on the MAE gap against the lookup table, a split-conformal 90% interval with coverage check, and errors by fuel type and vehicle class.

## Repository layout

```
data/      raw CSV
src/       features.py (cleaning + validation), train_evaluate.py, predict.py
tests/     pytest suite
results/   metrics and figures (generated)
models/    trained model (generated)
docs/      template.html, build_page.py, index.html (the webpage; GitHub Pages can serve this folder)
```

## AI assistance

Developed with an AI coding agent (Claude), which helped plan, write and debug the code and draft the webpage. See the separate reflection report.
