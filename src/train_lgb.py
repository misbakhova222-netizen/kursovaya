"""Baseline'ы: (1) сезонный наивный, (2) LightGBM. Запуск: python src/train_lgb.py --config configs/train.yaml"""
import argparse, json, os, random
from pathlib import Path
import numpy as np, pandas as pd, yaml, lightgbm as lgb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data as D, metrics as M

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/train.yaml")
ap.add_argument("--data_dir", default=None); a = ap.parse_args()
cfg = yaml.safe_load(open(a.config)); H = cfg["horizon"]; seed = cfg["seed"]
random.seed(seed); np.random.seed(seed)
Path("reports").mkdir(exist_ok=True)

raw = D.load_raw(a.data_dir or cfg["data_dir"])
df = D.build_features(raw, H)
tr, va, te = D.split(df)
print(f"train={len(tr)}, val={len(va)}, test={len(te)}, магазинов в train={tr.Store.nunique()}")

feats = D.CAT_COLS + D.num_cols(H)
Xtr, Xva, Xte = tr[feats], va[feats], te[feats]
ytr, yva, yte = np.log1p(tr.Sales), np.log1p(va.Sales), te.Sales.to_numpy(float)

# ---------- 1. Сезонный наивный: продажи в тот же день недели lag (кратный 7, >= H) ----------
naive_col = f"lag_{D.lag_days(H)[0] if H >= 7 else 7}"
def snaive(d):
    return np.expm1(d[naive_col].fillna(d["roll_28"]).to_numpy())
res = {"seasonal_naive": M.basic(yte, snaive(te))}
# вариант «2 недели назад»: у Rossmann промо чередуются, поэтому лаг 14 часто точнее лага 7
def snaive14(d):
    return np.expm1(d["lag_14"].fillna(d["roll_28"]).to_numpy())
res["seasonal_naive_14d"] = M.basic(yte, snaive14(te))

# ---------- 2. LightGBM с early stopping по ВАЛИДАЦИИ ----------
params = dict(objective="regression", metric="rmse", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              seed=seed, verbose=-1, n_jobs=os.cpu_count())
cat_idx = ["Store", "DayOfWeek", "StoreType", "Assortment", "StateHoliday", "Month"]
dtr = lgb.Dataset(Xtr, ytr, categorical_feature=cat_idx)
dva = lgb.Dataset(Xva, yva, reference=dtr)
hist = {}
model = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dtr, dva], valid_names=["train", "val"],
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200), lgb.record_evaluation(hist)])
model.save_model("models/lgb.txt", num_iteration=model.best_iteration)  # нужен для SHAP в analysis.py
p_val = np.expm1(model.predict(Xva, num_iteration=model.best_iteration))
p_te = np.expm1(model.predict(Xte, num_iteration=model.best_iteration))
# мультипликативная калибровка по ВАЛИДАЦИИ (компенсирует обратное преобразование из log) — честная замена «поправки смещения»
k = float(va.Sales.sum() / p_val.sum())
res["lightgbm"] = M.basic(yte, p_te)
res["lightgbm_calibrated_on_val"] = M.basic(yte, p_te * k)
res["lightgbm"]["best_iteration"] = int(model.best_iteration); res["calibration_factor_val"] = k
y_tr_naive = np.expm1(tr[naive_col].fillna(tr["roll_28"]))
res["lightgbm"]["MASE"] = M.mase(yte, p_te, tr.Sales, y_tr_naive)
res["seasonal_naive"]["MASE"] = M.mase(yte, snaive(te), tr.Sales, y_tr_naive)
res["val"] = {"lightgbm": M.basic(va.Sales, p_val), "seasonal_naive": M.basic(va.Sales, snaive(va))}

print(json.dumps(res, indent=1, ensure_ascii=False))
json.dump(res, open("reports/baseline_metrics.json", "w"), indent=1, ensure_ascii=False)
for col in ["StoreType", "Assortment", "Promo", "DayOfWeek"]:
    M.by_group(te, yte, p_te, col).to_csv(f"reports/lgb_wape_by_{col}.csv", index=False)
M.worst_cases(te, yte, p_te, 10).to_csv("reports/lgb_worst10.csv", index=False)

# ---------- Графики ----------
imp = pd.Series(model.feature_importance("gain"), index=feats).sort_values().tail(15)
plt.figure(figsize=(8, 5)); imp.plot.barh(color="teal"); plt.title("LightGBM: важность признаков (gain)")
plt.tight_layout(); plt.savefig("reports/lgb_importance.png", dpi=200); plt.close()
# прогноз vs факт по ОДНОМУ магазину (а не «первые 100 строк», которые на деле были двумя магазинами)
s = te[te.Store == te.Store.value_counts().idxmax()]
ps = np.expm1(model.predict(s[feats], num_iteration=model.best_iteration))
plt.figure(figsize=(11, 4)); plt.plot(s.Date, s.Sales, "k-", label="Факт"); plt.plot(s.Date, ps, "--", color="orange", label="LightGBM")
plt.title(f"Магазин {s.Store.iloc[0]}: факт и прогноз на {H} дн. вперёд (тест)"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("reports/lgb_forecast_store.png", dpi=200); plt.close()
daily = pd.DataFrame({"Date": te.Date.to_numpy(), "y": yte, "p": p_te}).groupby("Date").sum()
plt.figure(figsize=(11, 4)); plt.plot(daily.index, daily.y, "k-", label="Факт (сумма по сети)"); plt.plot(daily.index, daily.p, "--", color="orange", label="LightGBM")
plt.legend(); plt.grid(alpha=.3); plt.title("Суммарные продажи сети по дням (тест)"); plt.tight_layout(); plt.savefig("reports/lgb_forecast_total.png", dpi=200); plt.close()
err = yte - p_te
plt.figure(figsize=(7, 4)); plt.hist(err, bins=60, color="purple", alpha=.8); plt.axvline(0, color="red", ls="--")
plt.title("Распределение ошибок (факт − прогноз)"); plt.tight_layout(); plt.savefig("reports/lgb_errors.png", dpi=200); plt.close()
