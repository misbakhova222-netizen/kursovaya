"""Синтетические данные в формате Rossmann — ТОЛЬКО для проверки, что код работает без Kaggle-файлов.
Использование: python src/make_synthetic.py data_synth
Метрики на этих данных не имеют отношения к реальным результатам курсовой."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data_synth"); out.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
N = 40
dates = pd.date_range("2013-01-01", "2015-07-31")
store = pd.DataFrame({
    "Store": range(1, N + 1),
    "StoreType": rng.choice(list("abcd"), N), "Assortment": rng.choice(list("abc"), N),
    "CompetitionDistance": np.where(rng.random(N) < .1, np.nan, rng.integers(100, 30000, N)),
    "CompetitionOpenSinceMonth": np.where(rng.random(N) < .3, np.nan, rng.integers(1, 13, N)),
    "CompetitionOpenSinceYear": np.where(rng.random(N) < .3, np.nan, rng.integers(2005, 2014, N)),
    "Promo2": rng.integers(0, 2, N)})
p2 = store.Promo2 == 1
store["Promo2SinceWeek"] = np.where(p2, rng.integers(1, 50, N), np.nan)
store["Promo2SinceYear"] = np.where(p2, rng.integers(2010, 2014, N), np.nan)
store["PromoInterval"] = np.where(p2, rng.choice(["Jan,Apr,Jul,Oct", "Feb,May,Aug,Nov", "Mar,Jun,Sept,Dec"], N), None)
rows = []
for s in range(1, N + 1):
    base = rng.uniform(3000, 9000)
    d = dates[dates >= dates[rng.integers(0, 3)]]
    if s % 7 == 0:  # пропуск полугода, как у части магазинов Rossmann
        d = d[(d < "2014-07-01") | (d > "2014-12-31")]
    t = pd.DataFrame({"Store": s, "Date": d})
    t["DayOfWeek"] = t.Date.dt.dayofweek + 1
    t["Open"] = (t.DayOfWeek != 7).astype(int)
    t["Promo"] = ((t.DayOfWeek <= 5) & (t.Date.dt.isocalendar().week.astype(int) % 2 == 0)).astype(int)
    t["StateHoliday"] = np.where(rng.random(len(t)) < .01, "a", "0")
    t["SchoolHoliday"] = (t.Date.dt.month.isin([7, 8])).astype(int)
    mu = base * (1 + .35 * t.Promo) * (1 + .08 * np.sin(2 * np.pi * t.Date.dt.dayofyear / 365)) * \
         (1 + .12 * (t.DayOfWeek == 1)) * (1 - .1 * (t.DayOfWeek == 6)) * (1 + .0003 * np.arange(len(t)))
    t["Sales"] = (mu * rng.lognormal(0, .08, len(t))).round().astype(int) * t.Open
    t.loc[t.StateHoliday != "0", ["Open", "Sales"]] = 0
    t["Customers"] = (t.Sales / 9).astype(int)
    rows.append(t)
tr = pd.concat(rows).sort_values(["Date", "Store"], ascending=[False, True])
tr["Date"] = tr.Date.dt.strftime("%Y-%m-%d")
tr[["Store", "DayOfWeek", "Date", "Sales", "Customers", "Open", "Promo", "StateHoliday", "SchoolHoliday"]].to_csv(out / "train.csv", index=False)
store.to_csv(out / "store.csv", index=False)
print("готово:", out, len(tr), "строк")
