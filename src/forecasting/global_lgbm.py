"""
Global LightGBM forecaster, scored on the same rolling-origin backtest as the classical models.

One model learns from every region x product series at once (26 x 55 = 1,430 series), instead of
one model per 102-month series. It forecasts directly: for an origin month o and horizon h it
predicts log(price[o+h]) - log(price[o]) from what is known at o. No forecast is fed back in,
and future exchange rates are never needed.

Leakage guard: when refitting for a backtest origin whose first test month is t0, a training row
is kept only if its target month o+h is before t0, and every feature uses months <= o.

Run from the project root as `PYTHONPATH=src python -m forecasting.global_lgbm` to write
results/backtest_lgbm.csv (same columns as backtest_results.csv). Notebooks import `Panel`,
`fit`, `forecast`, `FEATURES`.
"""
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from forecasting import no_ml_predictions_v4 as bt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UKRAINE = "Україна"
SEED = 42

# Chosen before looking at backtest scores. MASE is an absolute error, so the model fits the
# median (L1) of the log change; the rest are conservative LightGBM defaults for ~1M rows.
PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              num_threads=os.cpu_count(), seed=SEED, deterministic=True, verbose=-1)
ROUNDS = 400

PRICE_FEATURES = ["chg_1m", "chg_3m", "chg_6m", "chg_12m", "vs_12m_mean", "volatility_12m",
                  "same_month_last_year", "same_month_2y_ago"]
CALENDAR_FEATURES = ["h", "target_month"]
ID_FEATURES = ["product", "region"]
FX_FEATURES = ["usd_chg_1m", "usd_chg_3m", "usd_chg_12m"]
FEATURES = PRICE_FEATURES + CALENDAR_FEATURES + ID_FEATURES + FX_FEATURES
FEATURE_GROUPS = {
    "recent price movement": ["chg_1m", "chg_3m", "chg_6m", "chg_12m", "vs_12m_mean", "volatility_12m"],
    "seasonal memory": ["same_month_last_year", "same_month_2y_ago"],
    "calendar": CALENDAR_FEATURES,
    "product and region": ID_FEATURES,
    "exchange rate": FX_FEATURES,
}
assert sorted(sum(FEATURE_GROUPS.values(), [])) == sorted(FEATURES), "every feature needs exactly one group"


class Panel:
    """All region x product log-price series as one matrix, and one feature row per
    (origin month, series, horizon). Rows whose target month is past the data have target NaN."""

    def __init__(self, prices_path=PROJECT_ROOT / "data" / "processed" / "avg_prices_monthly.csv",
                 fx_path=PROJECT_ROOT / "data" / "processed" / "usd_uah_monthly.csv"):
        p = pd.read_csv(prices_path, parse_dates=["date"])
        wide = p.pivot_table(index="date", columns=["region", "good"], values="value").asfreq("MS")
        wide = wide.where(wide > 0)                       # log needs positive prices
        self.dates = wide.index
        self.series = wide.columns                         # MultiIndex (region, good)
        self.log_price = np.log(wide.to_numpy(dtype=float))
        fx = pd.read_csv(fx_path, parse_dates=["date"]).set_index("date")["usd_uah"]
        missing_fx = self.dates.difference(fx.index)
        if len(missing_fx):
            raise ValueError(f"No exchange rate for {len(missing_fx)} months, e.g. {missing_fx[0].date()}")
        self.log_fx = np.log(fx.reindex(self.dates).to_numpy())
        self.rows = self.build_rows()

    def column(self, good, region=UKRAINE):
        return self.series.get_loc((region, good))

    def build_rows(self):
        L = self.log_price
        T, S = L.shape
        # Row i of `at` is month i - 24: indexing with month + 24 gives NaN before the data
        # starts and after it ends, so every lag and lead below is one plain lookup.
        pad = 24
        at = np.vstack([np.full((pad, S), np.nan), L, np.full((bt.H, S), np.nan)])
        fx = np.concatenate([np.full(pad, np.nan), self.log_fx])
        o = np.arange(T)

        def price(month):
            return at[month + pad]

        monthly = price(o) - price(o - 1)
        per_origin = {
            "chg_1m": monthly,
            "chg_3m": price(o) - price(o - 3),
            "chg_6m": price(o) - price(o - 6),
            "chg_12m": price(o) - price(o - 12),
            "vs_12m_mean": price(o) - pd.DataFrame(L).rolling(12).mean().to_numpy(),
            "volatility_12m": pd.DataFrame(monthly).rolling(12).std().to_numpy(),
        }
        usd = {f"usd_chg_{k}m": fx[o + pad] - fx[o + pad - k] for k in (1, 3, 12)}

        frames = []
        for h in range(1, bt.H + 1):
            block = {name: values.ravel() for name, values in per_origin.items()}
            block.update({
                # Last year's price for the target month, relative to now: the seasonal-naive signal.
                "same_month_last_year": (price(o + h - 12) - price(o)).ravel(),
                "same_month_2y_ago": (price(o + h - 24) - price(o - 12)).ravel(),
                "target": (price(o + h) - price(o)).ravel(),
                "origin_idx": np.repeat(o, S),
                "series_idx": np.tile(np.arange(S), T),
                "h": np.full(T * S, h),
                "target_month": np.repeat((self.dates + pd.DateOffset(months=h)).month, S),
            })
            block.update({name: np.repeat(values, S) for name, values in usd.items()})
            frames.append(pd.DataFrame(block))
        rows = pd.concat(frames, ignore_index=True)
        rows["product"] = pd.Categorical(self.series.get_level_values("good")[rows.series_idx])
        rows["region"] = pd.Categorical(self.series.get_level_values("region")[rows.series_idx])
        # A row needs today's price to be forecast from.
        has_price = np.isfinite(L.ravel()[rows.origin_idx * S + rows.series_idx])
        return rows[has_price].reset_index(drop=True)


def training_rows(panel, first_test_idx, series_mask=None):
    """The leakage guard: rows whose target month is before month index `first_test_idx`."""
    r = panel.rows
    keep = (r.origin_idx + r.h < first_test_idx) & r.target.notna()
    if series_mask is not None:
        keep &= series_mask[r.series_idx]
    return r[keep]


def fit(panel, first_test_idx, features=FEATURES, series_mask=None):
    """Booster trained on `training_rows` only."""
    train = training_rows(panel, first_test_idx, series_mask)
    data = lgb.Dataset(train[features], train.target,
                       categorical_feature=[f for f in features if f in ID_FEATURES])
    return lgb.train(PARAMS, data, ROUNDS)


def feature_rows(panel, origin_idx, column):
    """The 12 rows (h = 1..12) for one series forecast from month index `origin_idx`."""
    r = panel.rows
    x = r[(r.origin_idx == origin_idx) & (r.series_idx == column)].sort_values("h")
    if len(x) != bt.H:
        raise ValueError(f"Expected {bt.H} feature rows, found {len(x)}; is the origin price missing?")
    return x


def forecast(panel, booster, origin_idx, column, features=FEATURES):
    """Price forecasts for h = 1..12 from month index `origin_idx` (the last known month)."""
    change = booster.predict(feature_rows(panel, origin_idx, column)[features])
    return np.exp(panel.log_price[origin_idx, column] + change)


VARIANTS = {
    # name: (features, which series the model trains on)
    "LightGBM": (FEATURES, "all"),
    "LightGBM no FX": ([f for f in FEATURES if f not in FX_FEATURES], "all"),
    "LightGBM 6 series": ([f for f in FEATURES if f != "region"], "targets"),
}


def run_backtest(panel, y):
    """Scored backtest rows for every variant: same folds and MASE scale as the classical models."""
    targets_mask = np.zeros(len(panel.series), dtype=bool)
    targets_mask[[panel.column(g) for g in bt.SERIES]] = True
    rows = []
    for t in range(bt.INIT, len(y) - bt.H + 1, bt.STEP):
        origin = y.index[t]
        first_test_idx = panel.dates.get_loc(origin)
        for variant, (features, train_on) in VARIANTS.items():
            booster = fit(panel, first_test_idx, features, targets_mask if train_on == "targets" else None)
            for good in bt.SERIES:
                s = y[good]
                tr, te = s.iloc[:t], s.iloc[t:t + bt.H]
                scale = np.mean(np.abs(tr.values[bt.M:] - tr.values[:-bt.M]))
                fc = forecast(panel, booster, first_test_idx - 1, panel.column(good), features)
                for h in range(bt.H):
                    rows.append((good, variant, origin, h + 1, te.index[h], te.iloc[h], fc[h], scale))
        print(f"origin {origin.date()} done", flush=True)
    res = pd.DataFrame(rows, columns=["good", "model", "origin", "h", "date", "y", "yhat", "scale"])
    return bt.add_scores(res)


if __name__ == "__main__":
    panel = Panel()
    res = run_backtest(panel, bt.load_targets())
    res.to_csv(PROJECT_ROOT / "results" / "backtest_lgbm.csv", index=False, encoding="utf-8-sig")
    print(res.groupby("model")[["ase", "smape"]].mean().round(3))
