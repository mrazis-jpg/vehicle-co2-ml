"""Data cleaning, feature engineering and input validation for the vehicle CO2 model.

The model deliberately uses ONLY design specifications a buyer or fleet manager
knows before a vehicle is tested (make, class, engine, cylinders, transmission,
fuel type). Fuel-consumption columns are excluded because CO2 is a near-exact
physical function of fuel burned (see README / webpage, "Why not just use fuel
consumption?"), so using them would be target leakage.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

TARGET = "co2_g_km"

RAW_RENAME = {
    "Make": "make",
    "Model": "model",
    "Vehicle Class": "vehicle_class",
    "Engine Size(L)": "engine_l",
    "Cylinders": "cylinders",
    "Transmission": "transmission",
    "Fuel Type": "fuel_type",
    "Fuel Consumption City (L/100 km)": "fc_city",
    "Fuel Consumption Hwy (L/100 km)": "fc_hwy",
    "Fuel Consumption Comb (L/100 km)": "fc_comb",
    "Fuel Consumption Comb (mpg)": "fc_comb_mpg",
    "CO2 Emissions(g/km)": TARGET,
}

CATEGORICAL = ["make", "vehicle_class", "trans_type", "fuel_type"]
NUMERIC = ["engine_l", "cylinders", "gears"]
FEATURES = CATEGORICAL + NUMERIC

VALID_FUEL = {"X", "Z", "D", "E"}  # regular gas, premium gas, diesel, E85
VALID_TRANS_TYPES = {"A", "AM", "AS", "AV", "M"}
ENGINE_RANGE = (0.8, 8.5)   # litres, a little wider than the data (0.9-8.4)
CYL_RANGE = (2, 16)
GEAR_RANGE = (0, 10)        # 0 = continuously variable with no stated ratios


def split_transmission(code: str) -> tuple[str, int]:
    """'AS8' -> ('AS', 8); 'AV' -> ('AV', 0). Raises ValueError on junk."""
    m = re.fullmatch(r"(AM|AS|AV|A|M)(\d{0,2})", str(code).strip().upper())
    if not m:
        raise ValueError(f"Unrecognised transmission code: {code!r}")
    return m.group(1), int(m.group(2) or 0)


def load_clean(path: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read the raw CSV, drop exact duplicates and unusable rows, add features.

    Returns the cleaned frame and a log of how many rows each step removed.
    """
    log: dict[str, int] = {}
    df = pd.read_csv(path).rename(columns=RAW_RENAME)
    log["raw_rows"] = len(df)

    before = len(df)
    df = df.drop_duplicates()
    log["exact_duplicates_removed"] = before - len(df)

    before = len(df)
    df = df[df["fuel_type"].isin(VALID_FUEL)]  # drops the single natural-gas car
    log["unsupported_fuel_removed"] = before - len(df)

    before = len(df)
    df = df.dropna(subset=["engine_l", "cylinders", "transmission", TARGET])
    log["missing_removed"] = before - len(df)

    parts = df["transmission"].map(split_transmission)
    df = df.assign(
        trans_type=[p[0] for p in parts],
        gears=[p[1] for p in parts],
        make=df["make"].str.upper().str.strip(),
        vehicle_class=df["vehicle_class"].str.upper().str.strip(),
        group=df["make"].str.upper() + " | " + df["model"].str.upper(),
    ).reset_index(drop=True)
    log["clean_rows"] = len(df)
    return df, log


def validate_input(rec: dict[str, Any], known_makes: set[str], known_classes: set[str]
                   ) -> tuple[pd.DataFrame, list[str]]:
    """Validate one user-supplied vehicle spec.

    Returns a one-row feature frame plus a list of warnings. Raises ValueError
    for inputs that cannot be scored at all (missing / non-numeric / impossible).
    Unknown makes or classes are allowed but flagged: the model falls back to
    the other features and the prediction is less reliable.
    """
    required = ["make", "vehicle_class", "engine_l", "cylinders", "transmission", "fuel_type"]
    missing = [k for k in required if rec.get(k) in (None, "")]
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}")

    warnings: list[str] = []
    try:
        engine = float(rec["engine_l"])
        cyl = int(float(rec["cylinders"]))
    except (TypeError, ValueError):
        raise ValueError("engine_l and cylinders must be numbers") from None
    if engine != engine:  # NaN
        raise ValueError("engine_l must be a number")
    if not ENGINE_RANGE[0] <= engine <= ENGINE_RANGE[1]:
        raise ValueError(f"engine_l={engine} outside supported range {ENGINE_RANGE} L")
    if not CYL_RANGE[0] <= cyl <= CYL_RANGE[1]:
        raise ValueError(f"cylinders={cyl} outside supported range {CYL_RANGE}")

    fuel = str(rec["fuel_type"]).strip().upper()
    if fuel not in VALID_FUEL:
        raise ValueError(f"fuel_type must be one of {sorted(VALID_FUEL)} (got {fuel!r}); "
                         "electric and natural-gas vehicles are out of scope")

    ttype, gears = split_transmission(rec["transmission"])
    if not GEAR_RANGE[0] <= gears <= GEAR_RANGE[1]:
        raise ValueError(f"gears={gears} outside supported range {GEAR_RANGE}")

    make = str(rec["make"]).strip().upper()
    vclass = str(rec["vehicle_class"]).strip().upper()
    if make not in known_makes:
        warnings.append(f"Make {make!r} not seen in training data; scored as a rare make, so expect lower accuracy.")
    if vclass not in known_classes:
        warnings.append(f"Vehicle class {vclass!r} not seen in training data; scored as a rare class, so expect lower accuracy.")
    if engine / cyl > 1.0 or engine / cyl < 0.2:
        warnings.append("Unusual engine size per cylinder; check the inputs.")

    row = pd.DataFrame([{"make": make, "vehicle_class": vclass, "trans_type": ttype,
                         "fuel_type": fuel, "engine_l": engine, "cylinders": cyl,
                         "gears": gears}])
    return row[FEATURES], warnings
