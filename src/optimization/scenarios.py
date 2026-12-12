"""
Price scenarios around a forecast, for testing procurement plans and warehouse sizes.

Error model, fitted per product on backtest errors e_h = log(actual / forecast), h = 1..12:
    e_h = bias * h + start + sum_{k<=h} step_k
`start` is an error already present in the first month, `step_k` a monthly random walk; so the
error variance is start_var + step_var * h. Products are correlated separately in the two parts:
`start_corr` from the first-month errors, `step_corr` from the month-to-month changes of the error
within each forecast. Scenario prices are forecast * exp(e).

Small-sample warning: the backtest has 10 forecast origins, so `start_corr` rests on 10
observations per pair and `step_corr` on about 110; both are rough.

Stress scenarios are deliberate what-ifs, not draws from the model (`STRESSES`).
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class ErrorModel:
    products: list
    bias: np.ndarray            # mean log error added per month ahead
    start_sd: np.ndarray        # sd of the error already present at h = 1
    step_sd: np.ndarray         # sd of each further month's random-walk step
    start_corr: np.ndarray      # product x product correlation of the first-month errors
    step_corr: np.ndarray       # product x product correlation of the monthly steps

    @classmethod
    def fit(cls, forecasts, products, forecast_col="combined"):
        """Fit on rows of forecasts_vegetables.csv that have an actual price."""
        f = forecasts.dropna(subset=["actual"])
        f = f.assign(e=np.log(f["actual"] / f[forecast_col]))
        bias, start_sd, step_sd = [], [], []
        for good in products:
            g = f[f.good == good].groupby("h")["e"].agg(["mean", "var"])
            h = g.index.to_numpy(float)
            bias.append(float((g["mean"] * h).sum() / (h ** 2).sum()))          # mean = bias * h
            design = np.c_[np.ones_like(h), h]                                   # var = a + b h
            a, b = np.linalg.lstsq(design, g["var"].to_numpy(), rcond=None)[0]
            if a < 0:                                                            # keep variances valid
                a, b = 0.0, float((g["var"] * h).sum() / (h ** 2).sum())
            if b < 0:
                a, b = float(g["var"].mean()), 0.0
            start_sd.append(np.sqrt(a))
            step_sd.append(np.sqrt(b))
        wide = f.pivot_table(index=["origin", "h"], columns="good", values="e")[products]
        first_month = wide.xs(1, level="h")
        steps = wide.groupby(level="origin").diff().dropna()
        return cls(list(products), np.array(bias), np.array(start_sd), np.array(step_sd),
                   first_month.corr().to_numpy(), steps.corr().to_numpy())

    def simulate(self, forecast, n, rng):
        """n price paths: array (n, products, months) around `forecast` (products x months)."""
        forecast = np.asarray(forecast, dtype=float)
        P, T = forecast.shape
        start_chol = np.linalg.cholesky(self.start_corr + 1e-9 * np.eye(P))
        step_chol = np.linalg.cholesky(self.step_corr + 1e-9 * np.eye(P))
        start = (rng.standard_normal((n, P)) @ start_chol.T) * self.start_sd
        steps = (rng.standard_normal((n, T, P)) @ step_chol.T) * self.step_sd
        h = np.arange(1, T + 1)
        error = self.bias[None, :, None] * h + start[:, :, None] + np.cumsum(steps, axis=1).transpose(0, 2, 1)
        return forecast[None] * np.exp(error)

    def band(self, h, q):
        """Model quantile of the log error at horizon h, per product (for checking the fit)."""
        sd = np.sqrt(self.start_sd ** 2 + self.step_sd ** 2 * h)
        return self.bias * h + norm.ppf(q) * sd


def _autumn_winter(months):
    month = np.asarray(months.month)
    return (month >= 9) | (month <= 3)


def _scaled(p, mask, factor):
    p = p.copy()
    p[:, mask] *= factor
    return p


# Named what-if price paths: name -> f(forecast products x months, plan months) -> prices.
STRESSES = {
    "bad harvest": lambda p, months: _scaled(p, _autumn_winter(months), 1.4),       # Sep-Mar +40%
    "bumper harvest": lambda p, months: _scaled(p, _autumn_winter(months), 0.7),    # Sep-Mar -30%
    "devaluation": lambda p, months: _scaled(p, np.arange(p.shape[1]) >= 3, 1.15),  # +15% from month 4
    "early season": lambda p, months: np.concatenate([p[:, 1:], p[:, -1:]], axis=1),  # cycle a month early
}


def stress(forecast, months, kind):
    """One named what-if price path (products x months); `months` is the plan's DatetimeIndex."""
    if kind not in STRESSES:
        raise ValueError(f"Unknown stress scenario: {kind}; choose from {list(STRESSES)}")
    return STRESSES[kind](np.array(forecast, dtype=float), months)
