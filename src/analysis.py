"""Анализ итоговой модели: качество по группам, разбор ошибок (>=10 разных случаев), интерпретация, latency.
Запуск (после train_lgb.py, train_nn.py, export_onnx.py):  python src/analysis.py [--data_dir data]
Результаты: reports/an_*.csv и reports/an_*.png, сводка в reports/an_summary.json"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, lightgbm as lgb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data as D, metrics as M
from model import MLP

ap = argparse.ArgumentParser(); ap.add_argument("--data_dir", default="data"); ap.add_argument("--ckpt", default="models/best.pt")
ap.add_argument("--lgb", default="models/lgb.txt"); a = ap.parse_args()
Path("reports").mkdir(exist_ok=True)
rng = np.random.default_rng(42); S = {}
H = json.load(open("artifacts/preprocess.json"))["H"]

raw = D.load_raw(a.data_dir); df = D.build_features(raw, H); tr, va, te = D.split(df)
pre = D.Preprocessor.from_json("artifacts/preprocess.json")
ck = torch.load(a.ckpt, map_location="cpu"); e = ck["exp"]
net = MLP(ck["n_stores"], ck["n_num"], e["emb"], e["hidden"], e["dropout"], e["batchnorm"]); net.load_state_dict(ck["state"]); net.eval()
keep = ck["keep"]; names_num = [pre.cols[i] for i in keep]

def predict(cat, num):
    with torch.no_grad():
        return np.expm1(net(torch.from_numpy(cat), torch.from_numpy(num[:, keep])).numpy())

cat, num = pre.transform_nn(te); y = te.Sales.to_numpy(float); p = predict(cat, num)
te = te.copy(); te["pred"] = p; te["actual"] = y
S["nn_test"] = M.basic(y, p)

# ---------- 1. Качество по группам (итоговая нейросеть) ----------
te["Месяц"] = te.Date.dt.month
for col in ["StoreType", "Assortment", "Promo", "DayOfWeek", "Месяц", "SchoolHoliday"]:
    M.by_group(te, y, p, col).to_csv(f"reports/an_nn_wape_by_{col}.csv", index=False)
# WAPE по магазинам: распределение
g = te.groupby("Store").apply(lambda x: np.abs(x.actual - x.pred).sum() / x.actual.sum() * 100, include_groups=False)
S["store_wape_median"], S["store_wape_p90"], S["store_wape_max"] = float(g.median()), float(g.quantile(.9)), float(g.max())
S["stores_wape_over_20"] = int((g > 20).sum())
plt.figure(figsize=(7, 4)); plt.hist(g, bins=40, color="teal"); plt.axvline(g.median(), color="red", ls="--", label=f"медиана {g.median():.1f}%")
plt.xlabel("WAPE магазина на тесте, %"); plt.ylabel("число магазинов"); plt.title("Ошибка по магазинам (итоговая нейросеть)"); plt.legend()
plt.tight_layout(); plt.savefig("reports/an_store_wape_hist.png", dpi=200); plt.close()
lim = np.percentile(y, 99.5)
plt.figure(figsize=(5.5, 5.5)); plt.scatter(y, p, s=2, alpha=.25, color="navy"); plt.plot([0, lim], [0, lim], "r--")
plt.xlim(0, lim); plt.ylim(0, lim); plt.xlabel("Факт"); plt.ylabel("Прогноз"); plt.title("Прогноз и факт (тест)"); plt.tight_layout()
plt.savefig("reports/an_pred_vs_actual.png", dpi=200); plt.close()

# ---------- 2. Разбор ошибок: по одному худшему дню у 15 разных магазинов ----------
r = raw[["Store", "Date", "Promo"]].copy()
for k in (7, 14):
    t = r.copy(); t["Date"] = t["Date"] + pd.Timedelta(days=k); te = te.merge(t.rename(columns={"Promo": f"Promo_{k}d_ago"}), on=["Store", "Date"], how="left")
te["abs_err"] = (te.actual - te.pred).abs(); te["err_%"] = (te.pred - te.actual) / te.actual * 100
te["level_28d"] = np.expm1(te.roll_28)                       # средний уровень магазина за 28 дней до прогноза
te["fact_vs_level_%"] = (te.actual / te.level_28d - 1) * 100
def reason(x):
    if x.StateHoliday > 0: return "праздничный день"
    if x.Promo != x.Promo_14d_ago and x.Promo != x.Promo_7d_ago: return "статус промо отличается от прошлых недель"
    # при промо продажи обычно ~на 30% выше среднего за 28 дней, поэтому сравниваем с поправкой на промо
    adj = (x.actual / (x.level_28d * (1.3 if x.Promo == 1 else 1)) - 1) * 100
    if abs(adj) > 40: return f"резкая смена уровня продаж (факт {adj:+.0f}% к ожидаемому уровню с учётом промо)"
    return "не объясняется признаками — разобрать вручную"
worst = te.sort_values("abs_err", ascending=False).groupby("Store").head(1).head(15).copy()
worst["вероятная_причина"] = worst.apply(reason, axis=1)
cols = ["Store", "Date", "DayOfWeek", "actual", "pred", "err_%", "level_28d", "fact_vs_level_%", "Promo", "Promo_7d_ago", "Promo_14d_ago", "StateHoliday", "вероятная_причина"]
worst[cols].round(1).to_csv("reports/an_errors_15_stores.csv", index=False)
S["error_reasons"] = worst["вероятная_причина"].str.replace(r"\(.*\)", "", regex=True).value_counts().to_dict()
top = worst.Store.head(4).tolist()
fig, ax = plt.subplots(2, 2, figsize=(13, 7))
for axx, s in zip(ax.ravel(), top):
    z = te[te.Store == s].sort_values("Date"); axx.plot(z.Date, z.actual, "k-", label="Факт"); axx.plot(z.Date, z.pred, "--", color="orange", label="Прогноз")
    axx.set_title(f"Магазин {s}"); axx.grid(alpha=.3); axx.tick_params(axis="x", rotation=30); axx.legend()
plt.tight_layout(); plt.savefig("reports/an_worst_stores.png", dpi=200); plt.close()

# ---------- 3. Важность признаков нейросети: permutation importance (рост WAPE при перемешивании) ----------
base = S["nn_test"]["WAPE_%"]; cat_names = D.CAT_COLS; imp = {}
def wape(pp): return float(np.abs(y - pp).sum() / y.sum() * 100)
for j, n in enumerate(cat_names):
    d = []
    for _ in range(3):
        c2 = cat.copy(); c2[:, j] = rng.permutation(c2[:, j]); d.append(wape(predict(c2, num)) - base)
    imp[n] = float(np.mean(d))
for j, i in enumerate(keep):
    d = []
    for _ in range(3):
        n2 = num.copy(); n2[:, i] = rng.permutation(n2[:, i]); d.append(wape(predict(cat, n2)) - base)
    imp[pre.cols[i]] = float(np.mean(d))
groups = {"История продаж (lag_*, roll_*)": [c for c in names_num if c.startswith(D.HISTORY_FEATS_PREFIX)],
          "Промо (Promo, Promo2Active)": ["Promo", "Promo2Active"],
          "Календарь и праздники": ["DayOfWeek", "Month", "Day", "WeekOfYear", "StateHoliday", "IsStateHoliday", "SchoolHoliday"],
          "Магазин (Store, тип, ассортимент, конкурент)": ["Store", "StoreType", "Assortment", "CompDistLog", "CompOpenMonths", "CompMissing"]}
gi = {}
for gname, fs in groups.items():
    d = []
    for _ in range(3):
        c2, n2 = cat.copy(), num.copy()
        for f in fs:
            if f in cat_names: c2[:, cat_names.index(f)] = rng.permutation(c2[:, cat_names.index(f)])
            elif f in pre.cols and pre.cols.index(f) in keep: n2[:, pre.cols.index(f)] = rng.permutation(n2[:, pre.cols.index(f)])
        d.append(wape(predict(c2, n2)) - base)
    gi[gname] = float(np.mean(d))
pi = pd.Series(imp).sort_values(); pi.to_csv("reports/an_nn_permutation_importance.csv", header=["delta_WAPE_pp"])
pd.Series(gi).sort_values().to_csv("reports/an_nn_group_importance.csv", header=["delta_WAPE_pp"])
S["nn_group_importance_pp"] = gi
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
pi.tail(15).plot.barh(ax=ax[0], color="teal"); ax[0].set_title("Нейросеть: рост WAPE при перемешивании признака, п.п."); 
pd.Series(gi).sort_values().plot.barh(ax=ax[1], color="purple"); ax[1].set_title("По группам признаков, п.п.")
plt.tight_layout(); plt.savefig("reports/an_nn_importance.png", dpi=200); plt.close()

# ---------- 4. SHAP для LightGBM (встроенный pred_contrib, библиотека shap не нужна) ----------
bst = lgb.Booster(model_file=a.lgb); feats = D.CAT_COLS + D.num_cols(H)
sub = te.sample(5000, random_state=0); sv = bst.predict(sub[feats], pred_contrib=True)[:, :-1]
shap_mean = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(); shap_mean.to_csv("reports/an_lgb_shap_mean_abs.csv", header=["mean_abs_shap_log"])
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
shap_mean.tail(12).plot.barh(ax=ax[0], color="teal"); ax[0].set_title("LightGBM: средний |SHAP| (в лог-единицах)")
j = feats.index("Promo"); ax[1].scatter(sub["Promo"] + rng.normal(0, .04, len(sub)), sv[:, j], s=3, alpha=.3)
ax[1].set_xticks([0, 1]); ax[1].set_xlabel("Promo"); ax[1].set_ylabel("вклад в прогноз (log)"); ax[1].set_title("Вклад признака Promo")
plt.tight_layout(); plt.savefig("reports/an_lgb_shap.png", dpi=200); plt.close()
S["promo_shap_uplift_%"] = float((np.exp(sv[sub.Promo == 1, j].mean() - sv[sub.Promo == 0, j].mean()) - 1) * 100)

# ---------- 5. Полное время ответа (признаки + ONNX), как в приложении ----------
try:
    from inference import Forecaster
    f = Forecaster(); ts = []
    for i in range(300): 
        t0 = time.perf_counter(); f.predict(1 + i % 1115, "2015-07-%02d" % (10 + i % 20)); ts.append((time.perf_counter() - t0) * 1000)
    S["end_to_end_ms"] = {f"p{q}": round(float(np.percentile(ts, q)), 1) for q in (50, 95, 99)}
    from fastapi.testclient import TestClient
    import api
    cl = TestClient(api.app); ts = []
    for i in range(200):
        t0 = time.perf_counter(); cl.post("/predict", json={"store": 1 + i % 1115, "date": "2015-07-%02d" % (10 + i % 20)}); ts.append((time.perf_counter() - t0) * 1000)
    S["api_request_ms"] = {f"p{q}": round(float(np.percentile(ts, q)), 1) for q in (50, 95, 99)}
except Exception as ex:
    S["latency_error"] = repr(ex)
json.dump(S, open("reports/an_summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(S, indent=1, ensure_ascii=False))
