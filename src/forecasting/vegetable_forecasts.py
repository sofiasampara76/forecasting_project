"""
ETS, LightGBM and ETS+LightGBM forecasts for the five vegetables the supply-chain notebooks plan
(07: multi-product procurement, 08: warehouse scenarios).

Origins: the 10 backtest origins of the classical models, plus July 2025 (forecast made with all
data through June 2025, the plan the retailer would act on now). Every model is refitted at each
origin on data before it, exactly as in the backtests.

Run from the project root: `PYTHONPATH=src python -m forecasting.vegetable_forecasts`
Output: results/forecasts_vegetables.csv
  good, origin (first forecast month), h, date, actual (NaN past the data), ets, lightgbm,
  combined, ets_fallback (True where ETS failed its sanity check and the naive forecast was used)
"""
import warnings

import numpy as np
import pandas as pd

from forecasting import global_lgbm as gl
from forecasting import no_ml_predictions_v4 as bt

VEGETABLES = ["Картопля", "Морква", "Буряк", "Капуста білокачанна", "Цибуля ріпчаста"]
OUTPUT = gl.PROJECT_ROOT / "results" / "forecasts_vegetables.csv"


def national_prices(panel, good):
    return pd.Series(np.exp(panel.log_price[:, panel.column(good)]), index=panel.dates, name=good)


def ets_or_naive(train):
    """ETS as in the classical backtest; the naive forecast where ETS fails its sanity check."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return bt.guarded_forecast(bt.f_ets, train, bt.H), False
    except ValueError:
        return bt.f_naive(train, bt.H), True


def forecasts(panel, goods=VEGETABLES):
    first_test = list(range(bt.INIT, len(panel.dates) - bt.H + 1, bt.STEP)) + [len(panel.dates)]
    rows = []
    for t0 in first_test:
        booster = gl.fit(panel, t0)
        for good in goods:
            prices = national_prices(panel, good)
            ets, fell_back = ets_or_naive(prices.iloc[:t0])
            gbm = gl.forecast(panel, booster, t0 - 1, panel.column(good))
            dates = pd.date_range(panel.dates[t0 - 1] + pd.DateOffset(months=1), periods=bt.H, freq="MS")
            actual = prices.reindex(dates).to_numpy()
            rows.append(pd.DataFrame({
                "good": good, "origin": dates[0], "h": np.arange(1, bt.H + 1), "date": dates,
                "actual": actual, "ets": ets, "lightgbm": gbm,
                "combined": np.exp((np.log(ets) + np.log(gbm)) / 2), "ets_fallback": fell_back}))
        print(f"origin {dates[0].date()} done", flush=True)
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    out = forecasts(gl.Panel())
    out.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(f"{len(out):,} rows written to {OUTPUT}")
