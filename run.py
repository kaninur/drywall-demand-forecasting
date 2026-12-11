"""Full pipeline: load data -> quality checks -> lead/lag analysis -> backtest -> forecast -> charts.

Usage:
    python run.py                 # use the data snapshot in data/raw/
    python run.py --refresh-data  # download the latest data from FRED first
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.backtest import rolling_backtest, score
from src.data import check_quality, download, load
from src.models import (TARGET, GBMForecaster, _fit_sarimax,
                        sarima, sarimax_permits, seasonal_naive)

warnings.filterwarnings("ignore")

HORIZONS = [1, 3, 6]
TEST_START = "2018-12-01"           # first forecast origin; first forecast month is Jan 2019
BASELINE = "Seasonal naive"

# Palette: fixed categorical order; text and axes in neutral greys.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})

MODELS = {
    "Seasonal naive": seasonal_naive,
    "SARIMA": sarima,
    "SARIMAX + permits": sarimax_permits,
    "GBM, sales history only": GBMForecaster(use_construction=False),
    "GBM + construction indicators": GBMForecaster(use_construction=True),
}
MODEL_COLORS = dict(zip(MODELS, C))


def yoy(s: pd.Series) -> pd.Series:
    return (s / s.shift(12) - 1) * 100


def cross_correlations(df: pd.DataFrame, max_lag: int = 12) -> pd.DataFrame:
    """Correlation of gypsum YoY growth with indicator YoY growth k months earlier."""
    gy = yoy(df[TARGET])
    return pd.DataFrame({col: [gy.corr(yoy(df[col]).shift(k)) for k in range(max_lag + 1)]
                         for col in ("permits", "starts")}, index=range(max_lag + 1))


# ------------------------------------------------------------------ charts
def chart_history(df, out):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(df.index, df[TARGET], color=C[0], lw=1.5)
    ax.set_title("US gypsum product production index, monthly (2017 = 100)")
    ax.set_ylabel("Index")
    fig.savefig(out / "01_history.png")
    plt.close(fig)


def chart_leading(df, best_lag, out):
    gy = yoy(df[TARGET]).dropna()
    gp = yoy(df["permits"]).shift(best_lag).reindex(gy.index)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.plot(gp.index, gp, color=C[1], lw=1.5, label=f"Building permits, shifted {best_lag} months later")
    ax.plot(gy.index, gy, color=C[0], lw=2, label="Gypsum production")
    ax.set_title("Year-over-year growth: permits move first, gypsum follows")
    ax.set_ylabel("Change vs. same month last year (%)")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(out / "02_leading_indicator.png")
    plt.close(fig)


def chart_ccf(ccf, out):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    lags = ccf.index.values
    w = 0.38
    ax.bar(lags - w / 2, ccf["permits"], width=w, color=C[0], label="Building permits")
    ax.bar(lags + w / 2, ccf["starts"], width=w, color=C[1], label="Housing starts")
    ax.set_xticks(lags)
    ax.set_xlabel("Months the indicator is shifted earlier")
    ax.set_ylabel("Correlation of YoY growth")
    ax.set_title("How far ahead do construction indicators lead gypsum demand?")
    ax.legend(loc="lower left")
    fig.savefig(out / "03_cross_correlation.png")
    plt.close(fig)


def chart_scores(scores, out):
    names = list(MODELS)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.16
    for i, n in enumerate(names):
        s = scores[scores["model"] == n].set_index("h").reindex(HORIZONS)
        x = np.arange(len(HORIZONS)) + (i - (len(names) - 1) / 2) * w
        ax.bar(x, s["mape"], width=w * 0.9, color=MODEL_COLORS[n], label=n)
    ax.set_xticks(range(len(HORIZONS)))
    ax.set_xticklabels([f"{h} month{'s' if h > 1 else ''} ahead" for h in HORIZONS])
    ax.set_ylabel("Mean absolute % error (MAPE)")
    ax.set_title("Backtest error by model and horizon (lower is better)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", fontsize=9, ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.savefig(out / "04_backtest_error.png")
    plt.close(fig)


def chart_backtest_path(results, best, h, out):
    r = results[results["h"] == h]
    act = r[r["model"] == BASELINE].set_index("target_date")["actual"]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(act.index, act, color=INK, lw=2, label="Actual")
    for n, col in ((BASELINE, C[0]), (best, C[1])):
        s = r[r["model"] == n].set_index("target_date")["forecast"]
        ax.plot(s.index, s, color=col, lw=1.5, label=f"{n} forecast")
    ax.set_title(f"Backtest: forecasts made {h} months in advance vs. actual")
    ax.set_ylabel("Index (2017 = 100)")
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(out / "05_backtest_h{}.png".format(h))
    plt.close(fig)


def chart_forecast(df, fc, out):
    hist = df[TARGET].dropna().iloc[-36:]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hist.index, hist, color=INK, lw=2, label="Actual")
    ax.fill_between(fc.index, fc["lower80"], fc["upper80"], color=C[0], alpha=0.2, lw=0, label="80% interval")
    ax.plot(fc.index, fc["forecast"], color=C[0], lw=2, marker="o", ms=5, label="Forecast (SARIMA)")
    ax.plot([hist.index[-1], fc.index[0]], [hist.iloc[-1], fc["forecast"].iloc[0]], color=C[0], lw=2)
    ax.set_title("Next 6 months: gypsum production forecast")
    ax.set_ylabel("Index (2017 = 100)")
    ax.legend(loc="lower left", fontsize=9)
    fig.savefig(out / "06_forecast.png")
    plt.close(fig)


def pretty_feature(name: str) -> str:
    base = {"y": "Gypsum", "permits": "Permits", "starts": "Starts"}
    if name == "y_mom":
        return "Gypsum, month-on-month change"
    if name == "y_level_vs_12m_avg":
        return "Gypsum level vs. 12-month average"
    if name.endswith("_3m_vs_12m"):
        return f"{base[name.split('_')[0]]}: 3-month vs. 12-month average"
    src, _, lag = name.split("_")
    lag = int(lag.replace("lag", ""))
    when = "this month" if lag == 0 else f"{lag} month{'s' if lag > 1 else ''} earlier"
    return f"{base[src]} YoY growth, {when}"


def chart_importance(imp, out):
    imp = imp.sort_values()
    imp.index = [pretty_feature(i) for i in imp.index]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(imp.index, imp.values, color=C[0], height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Increase in error when the feature is shuffled")
    ax.set_title("What the gradient boosting model relies on (3 months ahead)")
    fig.savefig(out / "07_feature_importance.png")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-data", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--reuse-backtest", action="store_true",
                    help="reuse results/backtest_forecasts.csv instead of re-running the backtest (~3 min)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    if args.refresh_data:
        download()
    df = load()
    quality = check_quality(df)
    print("Data quality:", json.dumps(quality, indent=2))

    # 1. Lead/lag analysis
    ccf = cross_correlations(df)
    best_lag = int(ccf["permits"].idxmax())

    # 2. Backtest
    cached = out / "backtest_forecasts.csv"
    if args.reuse_backtest and cached.exists():
        results = pd.read_csv(cached, parse_dates=["origin", "target_date"])
    else:
        print("Running rolling backtest...")
        results = rolling_backtest(df, MODELS, HORIZONS, TEST_START)
    results.to_csv(out / "backtest_forecasts.csv", index=False)
    scores = score(results, BASELINE)
    scores.to_csv(out / "backtest_scores.csv", index=False)
    avg = scores.groupby("model")["mape"].mean().sort_values()
    best = avg.index[0]

    # 3. Forward forecast with the best-scoring simple model (SARIMA), 80% interval.
    #    Permits are left out here: in the backtest they added no accuracy to SARIMA.
    y = df[TARGET].dropna()
    h = max(HORIZONS)
    res = _fit_sarimax(y)
    future = pd.date_range(y.index[-1], periods=h + 1, freq="MS")[1:]
    pred = res.get_forecast(h)
    ci = pred.conf_int(alpha=0.2)
    fc = pd.DataFrame({"forecast": np.exp(pred.predicted_mean.values), "lower80": np.exp(ci.iloc[:, 0].values),
                       "upper80": np.exp(ci.iloc[:, 1].values)}, index=future)
    fc.to_csv(out / "forecast_next_6_months.csv", index_label="month")

    # 4. Feature importance of the GBM with construction indicators
    model, X, t = GBMForecaster(True).fit_full(df, 3)
    pi = permutation_importance(model, X, t, n_repeats=20, random_state=0,
                                scoring="neg_mean_absolute_error")
    imp = pd.Series(pi.importances_mean, index=X.columns).nlargest(10)

    # 5. Charts
    chart_history(df, out)
    chart_leading(df, best_lag, out)
    chart_ccf(ccf, out)
    chart_scores(scores, out)
    chart_backtest_path(results, best if best != BASELINE else avg.index[1], 3, out)
    chart_forecast(df, fc, out)
    chart_importance(imp, out)

    # 6. Summary
    yoy_last = (fc["forecast"].values / y.reindex(future - pd.DateOffset(months=12)).values - 1) * 100
    summary = {
        "data_quality": quality,
        "test_period": f"{results['target_date'].min().date()} to {results['target_date'].max().date()}",
        "n_origins": int(results["origin"].nunique()),
        "best_permit_lead_months": best_lag,
        "best_permit_correlation": round(float(ccf['permits'].max()), 3),
        "cross_correlation": ccf.round(3).to_dict(),
        "scores": scores.round(3).to_dict(orient="records"),
        "average_mape_by_model": avg.round(3).to_dict(),
        "best_model": best,
        "forecast": [{"month": str(d.date()), "forecast": round(r.forecast, 2), "lower80": round(r.lower80, 2),
                      "upper80": round(r.upper80, 2), "yoy_pct": round(float(g), 1)}
                     for (d, r), g in zip(fc.iterrows(), yoy_last)],
        "top_features_h3": imp.round(5).to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(summary, scores, out / "summary.md")
    print((out / "summary.md").read_text())


def write_markdown(s, scores, path):
    L = ["# Results summary", "",
         f"Backtest: {s['n_origins']} monthly forecast origins, target months {s['test_period']}.", "",
         "## Forecast accuracy (MAPE, %)", "",
         "| Model | " + " | ".join(f"{h} mo ahead" for h in HORIZONS) + " | Average |",
         "|---|" + "---:|" * (len(HORIZONS) + 1)]
    for m, a in s["average_mape_by_model"].items():
        vals = [scores[(scores.model == m) & (scores.h == h)]["mape"].iloc[0] for h in HORIZONS]
        L.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | {a:.2f} |")
    L += ["", "## RMSE improvement over the seasonal naive baseline (%)", "",
          "| Model | " + " | ".join(f"{h} mo ahead" for h in HORIZONS) + " |",
          "|---|" + "---:|" * len(HORIZONS)]
    for m in s["average_mape_by_model"]:
        vals = [scores[(scores.model == m) & (scores.h == h)]["rmse_skill_vs_baseline_pct"].iloc[0] for h in HORIZONS]
        L.append(f"| {m} | " + " | ".join(f"{v:+.1f}" for v in vals) + " |")
    L += ["", "## Leading indicators", "",
          f"Building permits lead gypsum production growth by {s['best_permit_lead_months']} months "
          f"(correlation of year-over-year growth: {s['best_permit_correlation']:.2f}).", "",
          "## Forecast for the next 6 months", "",
          "| Month | Forecast | 80% interval | vs. same month last year |", "|---|---:|---:|---:|"]
    for f in s["forecast"]:
        L.append(f"| {f['month'][:7]} | {f['forecast']:.1f} | {f['lower80']:.1f} to {f['upper80']:.1f} | {f['yoy_pct']:+.1f}% |")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
