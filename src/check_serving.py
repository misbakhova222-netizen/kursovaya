"""Проверка train/serve skew: прогноз сервиса (ONNX, признаки из истории) против прогноза обучающего конвейера (PyTorch) на 150 случайных строках теста.
Запуск (после train_nbeats.py, export_onnx.py, export_ensemble.py):  python src/check_serving.py"""
import json, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import data as D
from inference import Forecaster

raw = D.load_raw("data"); df = D.build_features(raw, 7); tr, va, te = D.split(df)
pred = np.load("reports/ensemble_test_pred.npy"); assert len(pred) == len(te), "reports/ensemble_test_pred.npy не от этого теста"
f = Forecaster(); te = te.assign(p=pred); te = te[te.Date >= f.first + pd.Timedelta(days=f.need_days + 1)]
te = te.sample(150, random_state=1); rel = []
for r in te.itertuples():
    rel.append(abs(f.predict(int(r.Store), str(r.Date.date()))["forecast"] - r.p) / r.p)
rep = {"n": len(rel), "max_rel_diff": float(np.max(rel)), "mean_rel_diff": float(np.mean(rel))}
json.dump(rep, open("reports/serving_check.json", "w"), indent=1); print(rep)
