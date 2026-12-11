"""Score a vehicle spec with the trained model, with input validation.

Examples:
  python src/predict.py --make TOYOTA --vehicle-class "SUV - SMALL" --engine-l 2.5 \
      --cylinders 4 --transmission AV --fuel-type X
  python src/predict.py --csv my_fleet.csv      # columns: make, vehicle_class, engine_l,
                                                # cylinders, transmission, fuel_type
Bad rows are reported and skipped; they never crash the batch.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import validate_input  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "model.joblib")
METRICS_PATH = os.path.join(ROOT, "results", "metrics.json")


def load():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("No trained model found. Run `python src/train_evaluate.py` first.")
    bundle = joblib.load(MODEL_PATH)
    half_width = None
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as fh:
            half_width = json.load(fh)["conformal_90"]["half_width_g_km"]
    return bundle, half_width


def predict_one(rec: dict, bundle=None, half_width=None) -> dict:
    """Return {'co2_g_km', 'interval_90', 'warnings'}; raises ValueError on invalid input."""
    if bundle is None:
        bundle, half_width = load()
    X, warnings = validate_input(rec, set(bundle["makes"]), set(bundle["classes"]))
    pred = float(bundle["model"].predict(X)[0])
    out = {"co2_g_km": round(pred, 1), "warnings": warnings}
    if half_width is not None:
        out["interval_90"] = [round(pred - half_width, 1), round(pred + half_width, 1)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv")
    for f in ["make", "vehicle-class", "engine-l", "cylinders", "transmission", "fuel-type"]:
        ap.add_argument(f"--{f}")
    a = ap.parse_args(argv)
    try:
        bundle, hw = load()
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    if a.csv:
        try:
            rows = pd.read_csv(a.csv).to_dict("records")
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            print(f"ERROR: could not read {a.csv}: {e}", file=sys.stderr)
            return 2
        results = []
        for i, r in enumerate(rows):
            try:
                results.append({"row": i, **predict_one(r, bundle, hw)})
            except ValueError as e:
                results.append({"row": i, "error": str(e)})
        print(json.dumps(results, indent=2))
        return 0

    rec = {"make": a.make, "vehicle_class": a.vehicle_class, "engine_l": a.engine_l,
           "cylinders": a.cylinders, "transmission": a.transmission, "fuel_type": a.fuel_type}
    try:
        print(json.dumps(predict_one(rec, bundle, hw), indent=2))
        return 0
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
