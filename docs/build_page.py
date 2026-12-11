"""Fill docs/template.html with numbers from results/metrics.json and embed the figures.

Usage: python docs/build_page.py [--repo-url URL]   ->  writes docs/index.html
"""
import argparse, base64, html, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")


def img(name):
    with open(os.path.join(R, name), "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/YOUR-USERNAME/vehicle-co2-ml")
    a = ap.parse_args()
    m = json.load(open(os.path.join(R, "metrics.json")))
    t, cv, d, best = m["test"], m["cv_train"], m["data"], m["selected_model"]
    look, gb = t["Lookup table (non-AI)"], t[best]
    f1 = lambda x: f"{x:.1f}"
    cls = {r["vehicle_class"]: r for r in m["by_class"]}
    fuel = {r["fuel_type"]: r for r in m["by_fuel"]}
    imp = m["permutation_importance_mae_increase"]

    rows = []
    for name in ["Overall mean (naive)", "Lookup table (non-AI)", "Ridge regression", "Random forest", best]:
        r = t[name]
        sel = ' class="sel"' if name == best else ""
        label = name + (" (selected)" if name == best else "")
        rows.append(f'<tr{sel}><td>{html.escape(label)}</td><td class="n">{f1(r["MAE"])}</td>'
                    f'<td class="n">{f1(r["RMSE"])}</td><td class="n">{r["R2"]:.2f}</td>'
                    f'<td class="n">{f1(r["MAPE_pct"])}%</td><td class="n">{f1(r["within_10pct"])}%</td></tr>')
    seen, worst = set(), []
    for w in m["worst_cases"]:
        key = (w["make"], w["model"])
        if key in seen:
            continue
        seen.add(key)
        worst.append(f'<tr><td>{html.escape(w["make"] if len(w["make"]) <= 3 else w["make"].title())} {html.escape(w["model"])}</td>'
                     f'<td>{w["engine_l"]} L, {w["cylinders"]} cyl, {html.escape(w["vehicle_class"].lower().replace(" - ", " "))}</td>'
                     f'<td class="n">{w["co2_g_km"]:.0f}</td><td class="n">{w["pred_model"]:.0f}</td></tr>')
        if len(worst) == 4:
            break

    gain = look["MAE"] - gb["MAE"]
    v = {
        "FIG1": img("fig1_mae_by_approach.png"), "FIG2": img("fig2_pred_vs_actual.png"),
        "FIG3": img("fig3_error_by_fuel.png"), "FIG4": img("fig4_fuel_vs_co2.png"),
        "GB_MAE": f1(gb["MAE"]), "LOOK_MAE": f1(look["MAE"]), "GB_W10": f"{gb['within_10pct']:.0f}",
        "GAIN": f1(gain), "GAIN_PCT": f"{100 * gain / look['MAE']:.0f}",
        "CI_LO": f1(-m["mae_diff_best_minus_lookup_95ci"][1]), "CI_HI": f1(-m["mae_diff_best_minus_lookup_95ci"][0]),
        "Q90": f1(m["conformal_90"]["half_width_g_km"]), "COV": f1(m["conformal_90"]["test_coverage_pct"]),
        "PHYS_MAE": f1(m["physics_check"]["MAE"]), "PHYS_R2": f"{m['physics_check']['R2']:.3f}",
        "RAW": f"{d['raw_rows']:,}", "DUP": f"{d['exact_duplicates_removed']:,}", "CLEAN": f"{d['clean_rows']:,}",
        "MAKES": str(d["makes"]), "CO2MIN": f"{d['co2_min']:.0f}", "CO2MAX": f"{d['co2_max']:.0f}",
        "TRAIN": f"{d['train_rows']:,}", "TRAIN_G": f"{d['train_groups']:,}",
        "TEST": f"{d['test_rows']:,}", "TEST_G": f"{d['test_groups']:,}",
        "CV_LOOK": f1(cv["Lookup table (non-AI)"]["MAE"]), "CV_RIDGE": f1(cv["Ridge regression"]["MAE"]),
        "CV_RF": f1(cv["Random forest"]["MAE"]), "CV_GB": f1(cv["Gradient boosting"]["MAE"]),
        "IMP_ENG": f1(imp["engine_l"]), "IMP_CLS": f1(imp["vehicle_class"]),
        "IMP_MAKE": f1(imp["make"]), "IMP_FUEL": f1(imp["fuel_type"]),
        "TEST_ROWS": "\n".join(rows), "WORST_ROWS": "\n".join(worst),
        "VAN_M": f1(cls["VAN - PASSENGER"]["mae_model"]), "VAN_L": f1(cls["VAN - PASSENGER"]["mae_lookup"]),
        "VAN_N": str(cls["VAN - PASSENGER"]["n"]),
        "SPV_M": f1(cls["SPECIAL PURPOSE VEHICLE"]["mae_model"]), "SPV_L": f1(cls["SPECIAL PURPOSE VEHICLE"]["mae_lookup"]),
        "SPV_N": str(cls["SPECIAL PURPOSE VEHICLE"]["n"]),
        "SUV_M": f1(cls["SUV - STANDARD"]["mae_model"]),
        "E85_M": f1(fuel["E85 (flex-fuel)"]["mae_model"]), "E85_L": f1(fuel["E85 (flex-fuel)"]["mae_lookup"]),
        "REPO_URL": html.escape(a.repo_url),
    }
    page = open(os.path.join(ROOT, "docs", "template.html")).read()
    page = re.sub(r"\{\{(\w+)\}\}", lambda mt: v[mt.group(1)], page)
    open(os.path.join(ROOT, "docs", "index.html"), "w").write(page)
    print("wrote docs/index.html", len(page) // 1024, "KB")


if __name__ == "__main__":
    main()
