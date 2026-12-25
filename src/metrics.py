import numpy as np
import pandas as pd


def basic(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
            "MAE": float(np.mean(np.abs(y - p))),
            "WAPE_%": float(np.abs(y - p).sum() / y.sum() * 100),
            "Bias": float(np.mean(p - y)),                       # >0 — завышаем прогноз
            "RMSPE_%": float(np.sqrt(np.mean(((y - p) / y) ** 2)) * 100)}  # метрика Kaggle


def mase(y, p, y_train, y_train_naive):
    """Стандартный MASE: MAE модели на тесте / MAE сезонного наивного прогноза на ОБУЧЕНИИ."""
    scale = np.mean(np.abs(np.asarray(y_train) - np.asarray(y_train_naive)))
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))) / scale)


def by_group(df, y, p, col):
    t = pd.DataFrame({"g": df[col].to_numpy(), "y": y, "p": p})
    g = t.groupby("g").apply(lambda x: pd.Series({"n": len(x), "WAPE_%": np.abs(x.y - x.p).sum() / x.y.sum() * 100,
                                                  "Bias": (x.p - x.y).mean()}), include_groups=False)
    return g.reset_index().rename(columns={"g": col})


def worst_cases(df, y, p, k=10):
    """k худших прогнозов — основа для раздела «анализ ошибок» (>=10 примеров с разбором причин)."""
    t = df[["Store", "Date", "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday", "Promo2Active"]].copy()
    t["actual"], t["pred"] = y, p
    t["abs_err"] = np.abs(y - p)
    t["err_%"] = (p - y) / y * 100
    return t.sort_values("abs_err", ascending=False).head(k)
