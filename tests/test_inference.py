import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, onnxruntime as ort
from inference import Forecaster


def test_onnx_loads_and_dynamic_batch():
    f = Forecaster()
    for B in (1, 5, 64):
        out = f.sess.run(None, {"cat": np.zeros((B, 6), np.int64), "num": np.zeros((B, f.n_in), np.float32)})[0]
        assert out.shape == (B,)


def test_no_future_leak_in_features(tmp_path):
    """Изменение продаж внутри окна (date-H, date] не должно менять прогноз (ни MLP, ни N-BEATS)."""
    import pandas as pd
    f = Forecaster(); d = f.last
    a = f.predict(1, d)["forecast"]
    h = f.hist.copy(); m = (h.Store == 1) & (h.Date > d - pd.Timedelta(days=f.H))
    h.loc[m, "Sales"] = h.loc[m, "Sales"] * 10
    p = tmp_path / "h.csv"; h.to_csv(p, index=False)          # модифицированная история -> новый сервис (окна N-BEATS строятся при загрузке)
    g = Forecaster(history_path=p)
    assert abs(a - g.predict(1, d)["forecast"]) < 1e-3


def test_ensemble_members_and_average():
    """Прогноз ансамбля — среднее прогнозов MLP и N-BEATS; все участники дают положительные числа."""
    f = Forecaster()
    if not f.nb: return                                       # ансамбль не обучен — проверка не нужна
    r = f.predict(1, f.last)
    assert len(r["members"]) == 1 + len(f.nb) and all(v > 0 for v in r["members"].values())
    assert abs(r["forecast"] - np.mean(list(r["members"].values()))) < 1.0


def test_nbeats_onnx_dynamic_batch():
    f = Forecaster()
    for name, sess in f.nb:
        for B in (1, 7):
            out = sess.run(None, {"cat": np.zeros((B, 6), np.int64), "seq": np.zeros((B, 3 * f.L), np.float32),
                                  "ex": np.zeros((B, len(f.keep) + 6), np.float32)})[0]
            assert out.shape == (B,)


def test_closed_day_not_forecast():
    """Воскресенье 19.07.2015: магазин закрыт — прогноз не строится."""
    f = Forecaster(); r = f.predict(1, "2015-07-19")
    assert r["closed"] is True and r["forecast"] == 0.0
