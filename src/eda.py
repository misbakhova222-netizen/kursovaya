"""Дополнительный EDA под требования 3.2 (распределения, корреляции, временные ряды, статистика по группам).
Запуск: python src/eda.py [--data_dir data]  -> reports/eda_*.png и eda_stats.json"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
ap = argparse.ArgumentParser(); ap.add_argument("--data_dir", default="data"); a = ap.parse_args()
Path("reports").mkdir(exist_ok=True)
train = pd.read_csv(Path(a.data_dir) / "train.csv", low_memory=False); store = pd.read_csv(Path(a.data_dir) / "store.csv")
df = train.merge(store, on="Store"); df["Date"] = pd.to_datetime(df["Date"])
op = df[(df.Open == 1)]
S = {"rows": len(df), "stores": int(df.Store.nunique()), "date_min": str(df.Date.min().date()), "date_max": str(df.Date.max().date()),
     "closed_share_%": round((df.Open == 0).mean() * 100, 2),
     "zero_sales_when_open": int(((df.Open == 1) & (df.Sales == 0)).sum()),
     "zero_sales_when_closed_share_%": round((df[df.Open == 0].Sales == 0).mean() * 100, 2),
     "nan_share_%": (df.isna().mean() * 100).round(2)[lambda s: s > 0].to_dict()}
# 1. Эффект промо + проверка значимости (в отчёте было «статистически значимо» без теста)
n = min(20000, (op.Promo == 1).sum(), (op.Promo == 0).sum())
a1, a0 = op[op.Promo == 1].Sales.sample(n, random_state=0), op[op.Promo == 0].Sales.sample(n, random_state=0)
u = stats.mannwhitneyu(a1, a0); S["promo_mean_uplift_%"] = round((op[op.Promo == 1].Sales.mean() / op[op.Promo == 0].Sales.mean() - 1) * 100, 1)
S["promo_mannwhitney_p"] = float(u.pvalue)
# 2. Временной ряд сети + сезонность
daily = op.groupby("Date").Sales.sum()
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
daily.plot(ax=ax[0, 0], lw=.7); ax[0, 0].set_title("Суммарные продажи сети по дням")
op.groupby(op.Date.dt.dayofweek + 1).Sales.mean().plot.bar(ax=ax[0, 1], color="teal"); ax[0, 1].set_title("Средние продажи по дню недели (1=Пн)")
op.groupby(op.Date.dt.month).Sales.mean().plot.bar(ax=ax[1, 0], color="orange"); ax[1, 0].set_title("Средние продажи по месяцам")
op.groupby("StoreType").Sales.mean().plot.bar(ax=ax[1, 1], color="purple"); ax[1, 1].set_title("Средние продажи по типу магазина")
plt.tight_layout(); plt.savefig("reports/eda_seasonality.png", dpi=200); plt.close()
# 3. Ряды нескольких магазинов
plt.figure(figsize=(12, 4))
for s in op.Store.unique()[:4]: op[op.Store == s].set_index("Date").Sales.rolling(7).mean().plot(label=f"магазин {s}")
plt.legend(); plt.title("Скользящее среднее (7 дн.) продаж отдельных магазинов"); plt.tight_layout(); plt.savefig("reports/eda_stores.png", dpi=200); plt.close()
# 4. Автокорреляция (обоснование лагов 7, 14, 28)
one = op[op.Store == op.Store.value_counts().idxmax()].set_index("Date").Sales.asfreq("D")
acf = [one.autocorr(k) for k in range(1, 36)]
plt.figure(figsize=(9, 3.5)); plt.bar(range(1, 36), acf, color="navy"); plt.axhline(0, color="k", lw=.5)
plt.title("Автокорреляция продаж магазина (пики на лагах 7, 14, 21, 28)"); plt.xlabel("лаг, дни"); plt.tight_layout(); plt.savefig("reports/eda_acf.png", dpi=200); plt.close()
# 5. Корреляции числовых признаков (ВАЖНО: Customers сильно коррелирует с Sales, но в день прогноза неизвестен!)
cols = ["Sales", "Customers", "Promo", "SchoolHoliday", "CompetitionDistance", "Promo2"]
S["corr_sales_customers"] = round(float(op[cols].corr().loc["Sales", "Customers"]), 3)
plt.figure(figsize=(6, 5)); sns.heatmap(op[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm"); plt.title("Корреляции"); plt.tight_layout(); plt.savefig("reports/eda_corr.png", dpi=200); plt.close()
json.dump(S, open("reports/eda_stats.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(S, indent=1, ensure_ascii=False))
