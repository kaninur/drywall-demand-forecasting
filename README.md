# Forecasting Drywall Demand with Construction Indicators

Can building permits and housing starts help a drywall producer plan production months ahead? This project tests that on **26 years of real US data**, using a rolling backtest that mimics how a planner would have used each model live.

**Target:** the US industrial production index for lime and gypsum products (NAICS 3274), monthly. Gypsum wallboard (drywall) is the main product of this industry, so the index is a public proxy for drywall demand.
**Candidate leading indicators:** new housing permits and housing starts.
**Source:** all three series are from [FRED](https://fred.stlouisfed.org), Federal Reserve Bank of St. Louis (IPG3274N, PERMITNSA, HOUSTNSA), not seasonally adjusted.

## Key findings

- **Permits lead gypsum production by about 4 months.** Year-over-year growth in permits correlates 0.53 with gypsum growth 4 months later. The relationship is clearest in big turns such as the 2006-2009 housing crash.
- **But correlation does not automatically improve forecasts.** Adding permits to a SARIMA model changed nothing (coefficient ≈ 0, p = 0.96). Once the model knows recent gypsum production, which already reflects the construction cycle, permits add no new linear information.
- **Permits do help a non-linear model at longer horizons.** For gradient boosting, adding construction indicators cut the 6-month error from 5.9% to 5.0% MAPE. Permits are the model's most important feature.
- **SARIMA is the best model overall,** and it is 61% more accurate than a same-month-last-year forecast 1 month ahead, and 19% more accurate 3 months ahead (RMSE).
- **At 6 months ahead, no model beats the simple seasonal baseline.** That is a useful planning fact: beyond about a quarter, production plans should rely on scenarios rather than point forecasts.

### Backtest accuracy (94 monthly forecast origins, Jan 2019 - Oct 2026)

| Model | MAPE 1 month ahead | 3 months | 6 months |
|---|---:|---:|---:|
| Seasonal naive (same month last year) | 4.89% | 4.92% | **4.86%** |
| SARIMA | **1.80%** | **3.95%** | 5.06% |
| SARIMAX + building permits | 1.81% | 3.95% | 5.06% |
| Gradient boosting, sales history only | 2.55% | 4.50% | 5.92% |
| Gradient boosting + construction indicators | 2.74% | 4.12% | 5.03% |

Full results: [`results/summary.md`](results/summary.md) · every individual forecast: [`results/backtest_forecasts.csv`](results/backtest_forecasts.csv)

## Charts

![Leading indicator](results/02_leading_indicator.png)
![Cross-correlation](results/03_cross_correlation.png)
![Backtest error](results/04_backtest_error.png)
![Backtest path](results/05_backtest_h3.png)
![Forecast](results/06_forecast.png)
![Feature importance](results/07_feature_importance.png)

## Method

1. **Data and quality checks.** Load the three series, align them by month, and check for gaps, duplicates and non-positive values (`src/data.py`).
2. **Lead/lag analysis.** Correlate year-over-year growth in gypsum production with growth in permits and starts shifted 0-12 months earlier.
3. **Models** (`src/models.py`):
   - *Seasonal naive* baseline: the value from the same month last year.
   - *SARIMA(1,1,1)(0,1,1)₁₂* on log production.
   - *SARIMAX*: the same model plus log permits lagged 6 months. The 6-month lag means every permit value the model uses was already published on the forecast date.
   - *Gradient boosting* (scikit-learn), one model per horizon (direct strategy). It predicts the log ratio between the target month and the same month last year, using lagged growth features. It is trained twice, with and without the construction indicators, to measure what they add.
4. **Rolling-origin backtest** (`src/backtest.py`). For each month from Dec 2018 on, every model is refit on data up to that month only and forecasts 1, 3 and 6 months ahead. Scores are computed only on forecasts every model made, so the comparison is like-for-like.
5. **Forecast.** SARIMA forecasts the next 6 months with an 80% prediction interval.

Unit tests (`tests/`) check data quality, the baseline definition, that features use no future data, and the scoring logic.

## Limitations

- The index measures US production, not sales to a particular company. A real producer would use its own shipment data as the target.
- Release dates are simplified. The model assumes all three series for month *t* are known at the end of month *t*, but in practice each is published 2-6 weeks later.
- The test period includes the COVID-19 shock (2020) and the 2022 rate rises, which are hard for any model.
- Feature importance is computed on the full-sample fit, so it describes the model, not the out-of-sample errors.

## Run it

```bash
pip install -r requirements.txt
python run.py                  # uses the data snapshot in data/raw/ (to Oct 2026)
python run.py --refresh-data   # downloads the latest data from FRED first
python run.py --reuse-backtest # re-draws charts without re-running the ~3-minute backtest
python -m pytest -q
```

## Project structure

```
data/raw/            FRED snapshots (IPG3274N, PERMITNSA, HOUSTNSA)
src/data.py          download, load, quality checks
src/models.py        seasonal naive, SARIMA, SARIMAX, gradient boosting
src/backtest.py      rolling-origin backtest and scoring
run.py               full pipeline, charts and summaries
tests/               unit tests
results/             charts, forecasts, scores
```

**Tools:** Python, pandas, statsmodels, scikit-learn, Matplotlib, pytest
