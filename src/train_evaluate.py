"""Train, compare and evaluate CO2 models. Reproduces every number and figure on the webpage.

Usage:  python src/train_evaluate.py            (from the repo root)
Outputs: results/metrics.json, results/*.png, results/test_predictions.csv, models/model.joblib
"""
from __future__ import annotations

import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from features import CATEGORICAL, FEATURES, NUMERIC, TARGET, load_clean  # noqa: E402

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "CO2_Emissions_Canada.csv")
OUT = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")

# Palette (validated reference palette, light mode)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
ACCENT, ACCENT_LIGHT = "#e8401a", "#f5b4a3"  # page accent (selected model)
GRAY, INK, INK2 = "#9a9a9a", "#191919", "#666666"


# --------------------------------------------------------------------------- models
def preprocessor(scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False), CATEGORICAL),
        ("num", num, NUMERIC),
    ])


def make_models() -> dict[str, Pipeline]:
    return {
        "Ridge regression": Pipeline([("prep", preprocessor(True)),
                                      ("m", RidgeCV(alphas=np.logspace(-2, 3, 20)))]),
        "Random forest": Pipeline([("prep", preprocessor(False)),
                                   ("m", RandomForestRegressor(n_estimators=400, min_samples_leaf=2,
                                                               n_jobs=-1, random_state=SEED))]),
        "Gradient boosting": Pipeline([("prep", preprocessor(False)),
                                       ("m", HistGradientBoostingRegressor(
                                           max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                           min_samples_leaf=10, l2_regularization=1.0,
                                           random_state=SEED))]),
    }


class LookupTableBaseline:
    """Non-AI rule of thumb an analyst could build in a spreadsheet:
    median CO2 for vehicles with the same class, fuel type and engine size (to 0.5 L).
    Falls back to (fuel, engine bin) -> (engine bin) -> overall median when a cell is empty."""

    levels = [["vehicle_class", "fuel_type", "ebin"], ["fuel_type", "ebin"], ["ebin"]]

    @staticmethod
    def _bin(df):
        return df.assign(ebin=(df["engine_l"] * 2).round() / 2)

    def fit(self, X, y):
        d = self._bin(X).assign(y=np.asarray(y))
        self.tables = [d.groupby(k)["y"].median() for k in self.levels]
        self.overall = float(np.median(y))
        return self

    def predict(self, X):
        d = self._bin(X)
        pred = pd.Series(np.nan, index=d.index)
        for keys, table in zip(self.levels, self.tables):
            idx = pd.MultiIndex.from_frame(d[keys]) if len(keys) > 1 else d[keys[0]]
            vals = pd.Series(table.reindex(idx).values, index=d.index)
            pred = pred.fillna(vals)
        return pred.fillna(self.overall).values


# --------------------------------------------------------------------------- metrics
def metrics(y, p) -> dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ape = np.abs(p - y) / y
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)),
        "MAPE_pct": float(100 * ape.mean()),
        "within_10pct": float(100 * (ape <= 0.10).mean()),
    }


def bootstrap_mae_diff(y, p_a, p_b, n=2000, seed=SEED):
    """95% CI for MAE(a) - MAE(b) by resampling test rows."""
    rng = np.random.default_rng(seed)
    ea, eb = np.abs(p_a - y), np.abs(p_b - y)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    diffs = ea[idx].mean(1) - eb[idx].mean(1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# --------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)
    df, clean_log = load_clean(DATA)

    # Hold out 20% of make+model groups: every trim/year of a test model is unseen in training.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, groups=df["group"]))
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    Xtr, ytr, Xte, yte = train[FEATURES], train[TARGET].values, test[FEATURES], test[TARGET].values
    assert not set(train["group"]) & set(test["group"]), "group leakage between train and test"

    # ---- 1. model selection by 5-fold grouped CV on the TRAINING set only
    cv = GroupKFold(n_splits=5)
    cv_results, oof = {}, {}
    candidates = {"Lookup table (non-AI)": LookupTableBaseline(), **make_models()}
    for name, model in candidates.items():
        if isinstance(model, LookupTableBaseline):
            p = np.empty(len(ytr))
            for a, b in cv.split(Xtr, ytr, train["group"]):
                p[b] = LookupTableBaseline().fit(Xtr.iloc[a], ytr[a]).predict(Xtr.iloc[b])
        else:
            p = cross_val_predict(model, Xtr, ytr, cv=cv, groups=train["group"], n_jobs=1)
        oof[name] = p
        cv_results[name] = metrics(ytr, p)
        print(f"CV  {name:24s} MAE={cv_results[name]['MAE']:.2f}")
    ml_names = [n for n in candidates if n != "Lookup table (non-AI)"]
    best = min(ml_names, key=lambda n: cv_results[n]["MAE"])
    print("Selected by CV:", best)

    # ---- 2. refit everything on the full training set, score once on the held-out test set
    test_results, test_pred = {}, {}
    test_pred["Overall mean (naive)"] = np.full(len(yte), ytr.mean())
    for name, model in candidates.items():
        model.fit(Xtr, ytr)
        test_pred[name] = model.predict(Xte)
    for name, p in test_pred.items():
        test_results[name] = metrics(yte, p)
        print(f"TEST {name:24s} " + " ".join(f"{k}={v:.2f}" for k, v in test_results[name].items()))
    final = candidates[best]
    joblib.dump({"model": final, "makes": sorted(train["make"].unique()),
                 "classes": sorted(train["vehicle_class"].unique())},
                os.path.join(MODELS, "model.joblib"))

    pb, pl = test_pred[best], test_pred["Lookup table (non-AI)"]
    ci = bootstrap_mae_diff(yte, pb, pl)

    # ---- 3. uncertainty: split-conformal 90% interval from out-of-fold CV residuals
    q90 = float(np.quantile(np.abs(oof[best] - ytr), 0.90))
    coverage = float(100 * (np.abs(pb - yte) <= q90).mean())

    # ---- 4. where it fails: subgroups and worst cases
    test = test.assign(pred_model=pb, pred_lookup=pl,
                       err_model=np.abs(pb - yte), err_lookup=np.abs(pl - yte))
    fuel_names = {"X": "Regular gasoline", "Z": "Premium gasoline", "D": "Diesel", "E": "E85 (flex-fuel)"}
    by_fuel = (test.groupby("fuel_type").agg(n=(TARGET, "size"), mae_model=("err_model", "mean"),
                                             mae_lookup=("err_lookup", "mean"))
               .rename(index=fuel_names).round(2))
    by_class = (test.groupby("vehicle_class").agg(n=(TARGET, "size"), mae_model=("err_model", "mean"),
                                                  mae_lookup=("err_lookup", "mean"))
                .sort_values("mae_model", ascending=False).round(2))
    worst = (test.sort_values("err_model", ascending=False)
             .head(8)[["make", "model", "vehicle_class", "engine_l", "cylinders", "transmission",
                       "fuel_type", TARGET, "pred_model", "err_model"]].round(1))

    # ---- 5. "Why not just use fuel consumption?" physics check (fit on train only)
    k = train.assign(r=train[TARGET] / train["fc_comb"]).groupby("fuel_type")["r"].median()
    phys = test["fc_comb"] * test["fuel_type"].map(k)
    physics = {"factor_g_per_L_x100": k.round(2).to_dict(), **metrics(yte, phys)}

    # ---- 6. permutation importance: MAE increase when one feature is shuffled on the test set
    rng = np.random.default_rng(SEED)
    base_mae = mean_absolute_error(yte, pb)
    importance = {}
    for f in FEATURES:
        incs = []
        for _ in range(5):
            Xs = Xte.copy()
            Xs[f] = rng.permutation(Xs[f].values)
            incs.append(mean_absolute_error(yte, final.predict(Xs)) - base_mae)
        importance[f] = float(np.mean(incs))

    # ---- 7. save
    summary = {
        "data": {**clean_log, "train_rows": len(train), "test_rows": len(test),
                 "train_groups": int(train["group"].nunique()), "test_groups": int(test["group"].nunique()),
                 "makes": int(df["make"].nunique()), "co2_mean": float(df[TARGET].mean()),
                 "co2_min": float(df[TARGET].min()), "co2_max": float(df[TARGET].max()),
                 "test_makes_unseen": sorted(set(test["make"]) - set(train["make"]))},
        "selected_model": best,
        "cv_train": cv_results,
        "test": test_results,
        "mae_diff_best_minus_lookup_95ci": ci,
        "conformal_90": {"half_width_g_km": q90, "test_coverage_pct": coverage},
        "by_fuel": by_fuel.reset_index().to_dict("records"),
        "by_class": by_class.reset_index().to_dict("records"),
        "worst_cases": worst.to_dict("records"),
        "physics_check": physics,
        "permutation_importance_mae_increase": dict(sorted(importance.items(), key=lambda x: -x[1])),
    }
    with open(os.path.join(OUT, "metrics.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    test.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)
    make_figures(summary, test, best, df)
    print(json.dumps({k: summary[k] for k in ["selected_model", "mae_diff_best_minus_lookup_95ci",
                                              "conformal_90"]}, indent=2))


# --------------------------------------------------------------------------- figures
def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)


def make_figures(s, test, best, df):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    # Fig 1: test MAE by approach
    order = ["Overall mean (naive)", "Lookup table (non-AI)", "Ridge regression", "Random forest",
             "Gradient boosting"]
    vals = [s["test"][n]["MAE"] for n in order]
    cols = [GRAY, GRAY] + [ACCENT if n == best else ACCENT_LIGHT for n in order[2:]]
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=160)
    bars = ax.barh(order[::-1], vals[::-1], color=cols[::-1], height=0.6)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=9, color=INK)
    ax.set_xlabel("Mean absolute error on held-out vehicle models (g CO₂/km) — lower is better")
    style(ax); ax.xaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_mae_by_approach.png")); plt.close(fig)

    # Fig 2: predicted vs actual (best model vs lookup)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=160, sharex=True, sharey=True)
    lim = (90, 530)
    for ax, col, title, c in [(axes[0], "pred_lookup", "Lookup table (non-AI)", GRAY),
                              (axes[1], "pred_model", best, ACCENT)]:
        ax.scatter(test[TARGET], test[col], s=9, alpha=0.45, color=c, edgecolors="none")
        ax.plot(lim, lim, color=INK2, lw=1, ls="--")
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("Actual CO₂ (g/km)"); style(ax)
    axes[0].set_ylabel("Predicted CO₂ (g/km)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_pred_vs_actual.png")); plt.close(fig)

    # Fig 3: error by fuel type
    bf = pd.DataFrame(s["by_fuel"]).sort_values("mae_model")
    y = np.arange(len(bf))
    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=160)
    ax.barh(y + 0.19, bf["mae_lookup"], height=0.36, color=GRAY, label="Lookup table (non-AI)")
    ax.barh(y - 0.19, bf["mae_model"], height=0.36, color=ACCENT, label=best)
    ax.set_yticks(y, [f"{f}  (n={n})" for f, n in zip(bf["fuel_type"], bf["n"])])
    ax.set_xlabel("Test MAE (g CO₂/km)"); style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_error_by_fuel.png")); plt.close(fig)

    # Fig 4: why fuel consumption is leakage
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=160)
    names = {"X": "Regular gas", "Z": "Premium gas", "D": "Diesel", "E": "E85"}
    for f, c in zip(["X", "Z", "D", "E"], [BLUE, AQUA, ORANGE, YELLOW]):
        d = df[df["fuel_type"] == f]
        ax.scatter(d["fc_comb"], d[TARGET], s=6, alpha=0.5, color=c, edgecolors="none", label=names[f])
    ax.set_xlabel("Combined fuel consumption (L/100 km)"); ax.set_ylabel("CO₂ (g/km)")
    ax.legend(frameon=False, fontsize=8, markerscale=2.5); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_fuel_vs_co2.png")); plt.close(fig)


if __name__ == "__main__":
    main()
