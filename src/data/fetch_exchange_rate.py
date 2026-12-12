"""
Monthly average official UAH per USD rate from the National Bank of Ukraine (public API, no key).

Used as an outside driver by the global LightGBM model: imported goods, fuel and fertiliser
are priced in dollars, so a weaker hryvnia tends to show up in retail prices with a lag.

Output: data/processed/usd_uah_monthly.csv (date = month start, usd_uah = mean daily rate).
"""
import json
import ssl
from pathlib import Path
from urllib.request import urlopen

import certifi
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT_ROOT / "data" / "processed" / "usd_uah_monthly.csv"
URL = ("https://bank.gov.ua/NBU_Exchange/exchange_site?start=20170101&end=20251231"
       "&valcode=usd&sort=exchangedate&order=asc&json")

# certifi's CA bundle: python.org builds on macOS ship without system root certificates
with urlopen(URL, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as response:
    rows = json.load(response)

daily = pd.DataFrame({
    "date": pd.to_datetime([r["exchangedate"] for r in rows], format="%d.%m.%Y"),
    "usd_uah": [float(r["rate_per_unit"]) for r in rows],
})
monthly = daily.set_index("date")["usd_uah"].resample("MS").mean().rename("usd_uah").reset_index()
if monthly["usd_uah"].isna().any():
    raise ValueError("Some months have no NBU rate; the API answer is incomplete")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
monthly.to_csv(OUTPUT, index=False)
print(f"{len(daily):,} daily rates -> {len(monthly)} months, "
      f"{monthly['date'].min().date()} to {monthly['date'].max().date()}, saved to {OUTPUT}")
