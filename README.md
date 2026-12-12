# Consumer Price Forecasting

A forecasting-course project using the State Statistics Service of Ukraine's published monthly average consumer prices. The primary source is [`data/raw/136.csv`](data/raw/136.csv), available from the [data.gov.ua dataset](https://data.gov.ua/dataset/c1cd8f39-c2ee-4f20-8c8a-6cdde6e6f343).

## Project question

How well can official monthly average prices in Ukraine be forecast 12 months ahead, and how can those forecasts drive purchasing decisions for a retailer? The retailer is **illustrative**: a regional chain of vegetable shops whose demand, storage and costs are explicitly labelled assumptions, because the source contains prices only.

The target is a published **price level**, not a consumer price index. The forecasting benchmark uses six national series: potatoes, carrots, eggs, pasteurized milk, A-95 gasoline and sunflower oil. The supply-chain part plans five vegetables: potatoes, carrots, beet, white cabbage and onion. Each product is forecast in its published unit.

| Course part | Where |
|---|---|
| 1. Data research | notebook 00 |
| 2. Data analysis | notebooks 01, 02 |
| 3. Time-series models | notebooks 03, 04 |
| 4. More complex models | notebook 05 |
| 5. Supply-chain optimization | notebooks 04 (one product), 07 (five products) |
| 6. Explainability and prescriptive analytics | notebook 06 |
| 7. Scenario simulation for warehouse optimization | notebook 08 |

## Current data snapshot

The current processed data contains 145,860 monthly average-price records for 55 products across 26 territorial categories, from January 2017 through June 2025 (102 months per region/product series). It contains 9,001 missing price values: 6,349 marked “Not available” and 2,652 marked “Not observed.” Missingness rises from 2022 onward, alongside source-documented changes in territorial coverage.

The six selected Ukraine-level baseline series each have 102 observations and no missing prices. The processed file retains missing values and source observation notes; it does not interpolate them. The 2022 coverage and price-regime changes should be considered when interpreting both seasonality and model performance.

## Repository structure

```text
data/
  raw/                 Original source files; do not edit
  processed/           Filtered monthly average-price data
notebooks/
  00_dataset_selection.ipynb
  01_data_preparation.ipynb
  02_eda_seasonality.ipynb
  03_forecasting_results.ipynb
  04_optimization_bridge.ipynb
  05_complex_models.ipynb
  06_explainability_prescriptive.ipynb
  07_supply_chain_optimization.ipynb
  08_scenario_simulation.ipynb
results/                Seasonality, backtest and forecast CSV outputs
  figures/              PNG charts written by notebooks 03-08 (used in the presentation)
src/
  data/                 Data extraction scripts (main CSV, final holdout from the XLSX, NBU exchange rate)
  eda/                  Supporting exploratory-analysis scripts
  forecasting/          Classical baselines (v4 is current and importable) and the global LightGBM model
  optimization/         Procurement linear programs (one product; five products with shared warehouse and budget)
                        and the price-scenario model
  reporting/            Shared chart labels and style for notebooks 03-08
README.md
requirements.txt
```

Both raw files come from the [data.gov.ua dataset page](https://data.gov.ua/dataset/c1cd8f39-c2ee-4f20-8c8a-6cdde6e6f343) and go in `data/raw/` (git-ignored): `136. Індекси споживчих цін.csv` saved as `136.csv`, and `136. Індекси споживчих цін.xlsx` saved as `136-indeksi-spozhivchikh-tsin.xlsx`. The CSV is the modelling snapshot (to June 2025). The XLSX was published later and continues the same series; `src/data/prepare_holdout.py` takes only the months it adds after the CSV (July–September 2025 at the time of writing) as a final out-of-sample check, after verifying that the two files agree on every overlapping value.

## Setup

Use Python 3.11 or a compatible version supported by the installed scientific packages. From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Alternatively, the existing local environment can be used with `.\venv\Scripts\python.exe`. Launch Jupyter from the project root so notebooks can locate the `data/` and `results/` folders:

```powershell
jupyter lab
```

The raw `136.csv` is approximately 520 MB. Ensure sufficient memory and disk space before preparing or reloading it.

## Reproducible workflow

Run the notebooks in order:

1. **Dataset context and selection** — [`notebooks/00_dataset_selection.ipynb`](notebooks/00_dataset_selection.ipynb) profiles the primary CSV, its indicators, frequencies, coverage, products, regions, units, and observation notes, then documents the six selected targets.
2. **Preparation and quality checks** — [`notebooks/01_data_preparation.ipynb`](notebooks/01_data_preparation.ipynb) extracts monthly `AVG_CONS_PRCS` records, writes `data/processed/avg_prices_monthly.csv`, checks coverage and missingness, builds the national target panel, and flags extreme monthly changes for review. Flags do not automatically remove observations.
3. **Seasonality and trend EDA** — [`notebooks/02_eda_seasonality.ipynb`](notebooks/02_eda_seasonality.ipynb) performs robust STL decomposition on log prices, compares annual profiles, creates diagnostic charts, and saves `results/seasonality_rank.csv`.
4. **Baseline forecasts (Block 3)** — [`notebooks/03_forecasting_results.ipynb`](notebooks/03_forecasting_results.ipynb) explains the models and metrics, ranks the models overall, by horizon, product, and regime, checks SARIMA convergence and fallbacks, and refits every model for the final July–September 2025 holdout. It needs the backtest CSVs and the holdout file (below).
5. **Bridge to optimization (Block 4)** — [`notebooks/04_optimization_bridge.ipynb`](notebooks/04_optimization_bridge.ipynb) states the procurement-planning linear program the forecasts feed, solves an illustrative version for carrots and potatoes with the backtest forecasts, and lists the current limitations and next steps.
6. **More complex models (project part 4)** — [`notebooks/05_complex_models.ipynb`](notebooks/05_complex_models.ipynb) evaluates a global LightGBM model trained on all 1,430 region × product series with the NBU exchange rate as an outside driver, two ablations (no exchange rate; six series only) and an ETS+LightGBM combination, on the same backtest and the same final holdout.
7. **Explainability and prescriptive analytics (project part 6)** — [`notebooks/06_explainability_prescriptive.ipynb`](notebooks/06_explainability_prescriptive.ipynb) explains LightGBM forecasts with SHAP values (overall, by horizon, and one audited forecast) and ETS forecasts by their level, trend and seasonal parts; then turns the June 2025 ETS+LightGBM forecast into a month-by-month purchasing recommendation for the assumed retailer, with the reason for each month, the forecast error each plan tolerates, and a backtest of whether following the plans pays.
8. **Supply-chain optimization (project part 5)** — [`notebooks/07_supply_chain_optimization.ipynb`](notebooks/07_supply_chain_optimization.ipynb) plans five vegetables jointly under a shared warehouse and a monthly budget, reports what relaxing each limit is worth (shadow prices), and backtests joint against separate plans.
9. **Scenario simulation for warehouse optimization (project part 7)** — [`notebooks/08_scenario_simulation.ipynb`](notebooks/08_scenario_simulation.ipynb) fits a model of forecast errors on the backtest, simulates thousands of price paths, chooses the warehouse size and planning strategy (on the forecast, or risk-averse by CVaR of cost or of regret), and tests the plans on stress scenarios.

Before notebooks 03–08, run from the project root (Windows paths shown; on macOS/Linux use `.venv/bin/python src/...`):

```powershell
.\venv\Scripts\python.exe .\src\data\prepare_prices.py                 # data/processed/avg_prices_monthly.csv
.\venv\Scripts\python.exe .\src\data\prepare_holdout.py                # data/processed/avg_prices_holdout.csv (~1 min, reads the XLSX)
.\venv\Scripts\python.exe .\src\data\fetch_exchange_rate.py            # data/processed/usd_uah_monthly.csv (NBU public API)
.\venv\Scripts\python.exe .\src\forecasting\no_ml_predictions_v4.py    # results/backtest_results.csv etc. (~20 s)
$env:PYTHONPATH = "src"; .\venv\Scripts\python.exe -m forecasting.global_lgbm   # results/backtest_lgbm.csv (a few minutes)
$env:PYTHONPATH = "src"; .\venv\Scripts\python.exe -m forecasting.vegetable_forecasts   # results/forecasts_vegetables.csv (~2 min)
.\venv\Scripts\python.exe .\src\eda\check_seasonality.py               # optional: results/seasonality_rank.csv
```

On macOS/Linux the two module steps are `PYTHONPATH=src .venv/bin/python -m forecasting.global_lgbm` and `... -m forecasting.vegetable_forecasts`. LightGBM on macOS may also need `brew install libomp`.

## Preliminary EDA findings

The current STL analysis uses a 12-month seasonal period and robust decomposition of log prices. Its variance-based strength measures are descriptive statistics, not p-values or tests of statistical significance.

- Carrots and eggs show comparatively strong seasonal components, with estimated seasonal amplitudes of about 95% and 64%, respectively. Potatoes have an estimated amplitude of about 63%.
- Eggs have a different estimated peak/trough pattern from the selected vegetables. Year-by-year profiles are included to check whether pooled seasonal patterns repeat consistently.
- Pasteurized milk has a relatively high seasonal-strength measure but a small estimated amplitude (about 3%). Strength and economic magnitude therefore should not be treated as interchangeable.
- A-95 gasoline and sunflower oil have weak seasonal-strength estimates in this analysis.
- Beet, cabbage, and bulb onion are additional seasonal-procurement candidates. Cabbage and onion have large estimated amplitudes but weak seasonal-strength estimates, which may indicate unstable year-to-year patterns or shocks.
- Trend strength is high in most series. The 2022 regime change and changes in territorial coverage limit simple extrapolation and motivate period-specific backtest reporting.

These are exploratory findings on the current data snapshot, not causal conclusions.

## Baseline forecasting and validation

The current version is [`src/forecasting/no_ml_predictions_v4.py`](src/forecasting/no_ml_predictions_v4.py). It evaluates seven non-ML methods:

- Naive and drift
- Seasonal naive and seasonal naive with a year-over-year adjustment
- STL plus drift
- Damped-trend ETS
- SARIMA

Validation uses an expanding-window rolling-origin design: 36 initial training months, a 12-month test horizon, and a 6-month step. For each 102-month target series, this creates 10 forecast origins. At every origin, the model is fit on past observations only; the next 12 months are held out for scoring. Results distinguish pre-2022, transition, and post-2022 forecast periods.

The script reports MAE, RMSE, MASE, and sMAPE, tracks SARIMA convergence, and records fallbacks to the naive forecast. Check all three outputs after each run:

- `results/backtest_results.csv`
- `results/sarima_convergence.csv`
- `results/fallbacks.csv`

The forecast scripts `no_ml_predictions.py`, `no_ml_predictions_v2.py`, and `no_ml_predictions_v3.py` are earlier experiment versions. Use v4 for the current workflow; earlier versions may overwrite result files.

Importing the module (as notebook 03 does) exposes `MODELS`, `load_targets`, and `guarded_forecast` without running the backtest or silencing warnings; both happen only when the file is executed as a script. SARIMA and ETS are fitted by numerical optimisers, so their forecasts can differ slightly between machines and library versions; the four naive-family benchmarks are exact.

**Main baseline findings** (full tables and charts in notebook 03; numbers from the run of 2026-11-15):

- Naive is a hard benchmark. ETS is best overall but only about 7% better than naive over 12 months; averaged over 1–3 months ahead, naive, ETS, and SARIMA are nearly tied.
- Pure seasonal naive is the worst model: the price level moves too much for last year's value to be a good guess. ETS and SARIMA, which model level and seasonality together, beat naive by 10–24% at 3–7 months ahead; from 9 months drift is best.
- The best model differs by product (ETS: potato, eggs, sunflower oil; SARIMA: carrot; drift: milk; naive: gasoline).
- On the July–September 2025 holdout, ETS and SARIMA have the lowest mean MASE because no product goes badly wrong for them.

## More complex models (project part 4)

[`src/forecasting/global_lgbm.py`](src/forecasting/global_lgbm.py) trains one LightGBM model on every region × product series at once. It forecasts the log price change 1–12 months ahead directly, from recent price changes, last year's seasonal pattern, calendar month, product and region, and recent changes in the NBU USD/UAH rate. Model settings were fixed before scoring. At each backtest origin, a training row is used only if its target month is before the first test month (`training_rows`). Notebook 05 checks this on the rows `fit` actually uses, for every origin, and checks that replacing all later prices and exchange rates with noise changes no earlier feature.

**Main findings** (notebook 05; run of 2026-12-12):

- LightGBM alone (mean MASE 1.78) beats naive (1.85) but not ETS (1.71) overall. With 3–4 years of history (pre-2022 origins) it is no better than naive; from 2022 it is the best single model.
- The exchange rate and pooling all series each improve LightGBM a little (about 0.03–0.04 MASE).
- An equal-weight ETS+LightGBM combination ties ETS on average, has the lowest error averaged over 1–3 months ahead and beats ETS in 58% of folds.
- On the July–September 2025 holdout LightGBM expected potato and carrot prices to keep rising when they fell sharply after harvest; ETS stays best there.

## Explainability and prescriptive analytics (project part 6)

Notebook 06 uses LightGBM's exact tree SHAP values (`pred_contrib`). Plans come from [`src/optimization/procurement.py`](src/optimization/procurement.py). `cost_of_kg_used` traces each plan's stock first-in, first-out, so each month's recommendation states what the kg used really cost and which month they were bought in; the monthly savings add up to the plan's saving. `break_even_rise` gives the price rise that makes storing for *k* months pay (the linear program's switching point when storage space is not the limit).

**Main findings** (notebook 06; run of 2026-12-12):

- LightGBM relies on product identity, seasonal memory, the horizon and the exchange rate; the exchange rate's share grows with the horizon. Region identity adds almost nothing.
- SHAP shows why LightGBM expected carrots to get dearer in July 2025: product and calendar effects outweighed three signals pointing down. Carrot prices have moved both ways from June to July in past years.
- For the assumed retailer, the June 2025 forecast recommends stocking carrots in November and again in April (expected saving 10.4%). The carrot plan tolerates a 30% overestimate of later prices, and backtest carrot plans never lost money. For potatoes every forecast-driven plan lost money on average in the backtest, so the recommendation is to buy month by month.

## Supply-chain optimization (project part 5)

[`src/optimization/portfolio.py`](src/optimization/portfolio.py) plans the five vegetables in one linear program: per-product stock balances with their own spoilage, one shared warehouse, and a monthly budget that always covers the dearest month's need but limits buying ahead. It returns the shadow prices of space and cash. Notebook 04 keeps the one-product version ([`procurement.py`](src/optimization/procurement.py)).

**Main findings** (notebook 07; run of 2026-12-12):

- The July 2025 – June 2026 joint plan builds stock in October–December and saves 6.1% against buying every month at forecast prices. Cash binds first (October–November), then space (November–December); one more kg of space in December is worth 2.7 UAH, five times the monthly storage cost.
- With the same warehouse and nearly the same total budget split between products, joint planning is 1.3% cheaper than separate plans at forecast prices (every origin), but at actual prices that gain is lost in forecast error (joint better in 4 of 10 origins).
- In the backtest the joint plan saved 2.6% on average (perfect foresight 11.2%) and lost money in 1 of 10 origins. A budget set at forecast prices was exceeded in 2.2 months a year, but monthly buying would have exceeded it in 1.8: the budget needs headroom for forecast error.

## Scenario simulation for warehouse optimization (project part 7)

[`src/optimization/scenarios.py`](src/optimization/scenarios.py) models forecast errors per vegetable (an error present from the first month, a monthly random walk and a small drift), fitted on the backtest, with separate cross-product correlations for the first-month errors and the monthly steps, and defines four stress scenarios (`STRESSES`). `portfolio.risk_averse_plan` minimises CVaR of either cost or regret (cost minus buying every month) over simulated scenarios; plans are scored on separate scenarios.

**Main findings** (notebook 08; run of 2026-12-12):

- The error model covers 81–88% of backtest errors in its 80% band, but July–September 2025 prices for potato, carrot and beet fell into the lowest 0–7% of scenarios: the downside is understated, and simulated savings are optimistic.
- Planning on the forecast, the expected saving after rent flattens beyond about 15,000 kg, while the chance of doing worse than not planning rises (4.2% at 5,000 kg, 7.0% at 15,000 kg, 8.7% at 30,000 kg).
- Minimising the worst bills (CVaR of cost) makes the plan lose to monthly buying in 18–22% of scenarios. Minimising regret keeps that chance at 2.5% for about half the expected saving, needs no more than about 10,000 kg, and stays positive in all four stress scenarios.
- Recommendation: about 15,000 kg with the forecast plan if a ~7% chance of underperforming is acceptable; otherwise 10,000 kg with the regret-protected plan. Re-plan monthly. With 10 backtest origins the correlation estimates, and so the risk percentages, are indicative.

## Limitations and next steps

The source contains retail prices but no quantities, demand, wholesale prices or costs: the retailer's demand, storage, spoilage, budget and rent are assumptions, and price elasticity cannot be estimated. With 102 months and a 2022 regime break, every comparison rests on 10 backtest origins. Plans are made once a year; the natural next steps are monthly re-planning (re-solving as each month's price arrives), error scenarios that also reflect the 2025 harvest fall, features for this year's seasonal timing in the LightGBM model, and real operational data.

## Dependencies

Dependencies are listed in [`requirements.txt`](requirements.txt). Notebooks and documentation are in English; original product and region labels are kept as published in the source data.
