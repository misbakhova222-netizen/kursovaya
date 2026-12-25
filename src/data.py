"""Подготовка данных Rossmann: загрузка, признаки без утечек, хронологическое разбиение.

Ключевая идея: прогноз делается на H дней вперёд (по умолчанию H=7).
Любой признак из истории продаж берётся не позднее чем за H дней до прогнозируемого дня,
поэтому в обучении и в web-приложении используется одна и та же логика (нет train/serve skew).
Признак Customers НЕ используется: в день прогноза его ещё нет.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_END = "2014-12-31"
VAL_START, VAL_END = "2015-01-01", "2015-05-31"
TEST_START = "2015-06-01"

CAT_COLS = ["Store", "DayOfWeek", "StoreType", "Assortment", "StateHoliday", "Month"]
STATE_MAP = {"0": 0, "a": 1, "b": 2, "c": 3}
TYPE_MAP = {"a": 0, "b": 1, "c": 2, "d": 3}
ASSORT_MAP = {"a": 0, "b": 1, "c": 2}
INTERVALS = {"Jan,Apr,Jul,Oct": [1, 4, 7, 10],
             "Feb,May,Aug,Nov": [2, 5, 8, 11],
             "Mar,Jun,Sept,Dec": [3, 6, 9, 12]}


def lag_days(H: int):
    """Лаги в календарных днях: кратные 7 (тот же день недели), не меньше H."""
    m0 = math.ceil(H / 7)
    days = {7 * (m0 + j) for j in range(4)}
    if H < 7:
        days.add(H)
    return sorted(days)


def num_cols(H: int):
    lags = [f"lag_{d}" for d in lag_days(H)]
    return lags + ["roll_7", "roll_28", "Promo", "SchoolHoliday", "IsStateHoliday",
                   "Promo2Active", "CompDistLog", "CompOpenMonths", "CompMissing",
                   "Day", "WeekOfYear"]


HISTORY_FEATS_PREFIX = ("lag_", "roll_")


def load_raw(data_dir: str) -> pd.DataFrame:
    train = pd.read_csv(Path(data_dir) / "train.csv", low_memory=False)
    store = pd.read_csv(Path(data_dir) / "store.csv")
    df = train.merge(store, on="Store", how="left")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def build_features(df: pd.DataFrame, H: int = 7) -> pd.DataFrame:
    """Возвращает таблицу признаков для ВСЕХ строк df (в т.ч. закрытых дней).
    df: колонки train.csv + store.csv. Строки с Sales=NaN допустимы (будущий день)."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    # 1. История на календарной сетке (Дата x Магазин). Закрытый день = NaN, а не 0.
    y = np.log1p(df["Sales"].where(df["Open"] == 1))
    wide = (pd.DataFrame({"Date": df["Date"], "Store": df["Store"], "y": y})
            .pivot_table(index="Date", columns="Store", values="y", aggfunc="first", dropna=False))
    # сетка должна покрывать и будущие дни (Sales=NaN), иначе у них не будет признаков
    wide = wide.reindex(pd.date_range(df["Date"].min(), df["Date"].max(), freq="D"))
    feats = {}
    for d in lag_days(H):
        feats[f"lag_{d}"] = wide.shift(d)
    base = wide.shift(H)  # всё, что известно на момент прогноза
    feats["roll_7"] = base.rolling(7, min_periods=3).mean()
    feats["roll_28"] = base.rolling(28, min_periods=7).mean()
    hist = pd.concat({k: v.stack(future_stack=True) if hasattr(v, "stack") else v
                      for k, v in feats.items()}, axis=1)
    hist.index.names = ["Date", "Store"]
    hist = hist.reset_index()
    out = df.merge(hist, on=["Date", "Store"], how="left")

    # 2. Календарь и промо (всё это известно заранее)
    out["DayOfWeek"] = out["Date"].dt.dayofweek          # 0..6
    out["Month"] = out["Date"].dt.month - 1               # 0..11
    out["Day"] = out["Date"].dt.day
    out["WeekOfYear"] = out["Date"].dt.isocalendar().week.astype(int)
    sh = out["StateHoliday"].astype(str)
    out["StateHoliday"] = sh.map(STATE_MAP).fillna(0).astype(int)
    out["IsStateHoliday"] = (out["StateHoliday"] > 0).astype(int)
    out["StoreType"] = out["StoreType"].map(TYPE_MAP).astype(int)
    out["Assortment"] = out["Assortment"].map(ASSORT_MAP).astype(int)

    # 3. Promo2: активна ли периодическая акция в этом месяце
    start_ok = ((out["Date"].dt.year > out["Promo2SinceYear"]) |
                ((out["Date"].dt.year == out["Promo2SinceYear"]) &
                 (out["WeekOfYear"] >= out["Promo2SinceWeek"])))
    in_month = np.zeros(len(out), dtype=bool)
    for name, months in INTERVALS.items():
        in_month |= ((out["PromoInterval"] == name) & out["Date"].dt.month.isin(months)).to_numpy()
    out["Promo2Active"] = ((out["Promo2"] == 1) & start_ok & in_month).astype(int)

    # 4. Конкуренты: пропуски НЕ удаляем, а кодируем (расстояние -> log, флаг пропуска)
    out["CompMissing"] = out["CompetitionOpenSinceYear"].isna().astype(int)
    months_open = ((out["Date"].dt.year - out["CompetitionOpenSinceYear"]) * 12 +
                   (out["Date"].dt.month - out["CompetitionOpenSinceMonth"]))
    out["CompOpenMonths"] = months_open.fillna(0).clip(0, 120)
    out["CompDistLog"] = np.log1p(out["CompetitionDistance"])  # NaN -> заполним медианой train
    return out


def split(df: pd.DataFrame):
    """Хронологическое разбиение. Для обучения/оценки берём только открытые дни с продажами."""
    d = df[(df["Open"] == 1) & (df["Sales"] > 0) & df["roll_28"].notna()].copy()
    tr = d[d["Date"] <= TRAIN_END]
    va = d[(d["Date"] >= VAL_START) & (d["Date"] <= VAL_END)]
    te = d[d["Date"] >= TEST_START]
    return tr.copy(), va.copy(), te.copy()


class Preprocessor:
    """Всё, что считается ТОЛЬКО по train: медиана расстояния, mean/std числовых признаков.
    Сохраняется в JSON и используется в web-приложении."""

    def __init__(self, H=7):
        self.H = H
        self.cols = num_cols(H)
        self.comp_median = None
        self.mean, self.std = {}, {}
        self.n_stores = None

    def fit(self, train_df):
        self.comp_median = float(train_df["CompDistLog"].median())
        t = self._fill(train_df)
        for c in self.cols:
            self.mean[c] = float(t[c].mean())
            self.std[c] = float(t[c].std() or 1.0)
        self.n_stores = int(train_df["Store"].max())
        return self

    def _fill(self, df):
        df = df.copy()
        df["CompDistLog"] = df["CompDistLog"].fillna(self.comp_median)
        # пропуски в лагах (магазин был закрыт неделю назад) -> средний уровень магазина roll_28
        for c in self.cols:
            if c.startswith("lag_") or c == "roll_7":
                df[c] = df[c].fillna(df["roll_28"])
        return df

    def transform_nn(self, df):
        df = self._fill(df)
        num = np.stack([(df[c].to_numpy(float) - self.mean[c]) / self.std[c] for c in self.cols], 1)
        cat = np.stack([(df["Store"] - 1).to_numpy(), df["DayOfWeek"].to_numpy(),
                        df["StoreType"].to_numpy(), df["Assortment"].to_numpy(),
                        df["StateHoliday"].to_numpy(), df["Month"].to_numpy()], 1)
        return cat.astype(np.int64), num.astype(np.float32)

    def to_json(self, path):
        json.dump({"H": self.H, "cols": self.cols, "comp_median": self.comp_median,
                   "mean": self.mean, "std": self.std, "n_stores": self.n_stores,
                   "cat_cols": CAT_COLS, "target": "log1p(Sales)"},
                  open(path, "w"), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, path):
        j = json.load(open(path))
        p = cls(j["H"]); p.comp_median = j["comp_median"]
        p.mean, p.std, p.n_stores = j["mean"], j["std"], j["n_stores"]
        return p


def make_history_tail(raw: pd.DataFrame, path, since="2015-03-01"):
    """Небольшой срез для демо web-приложения (крупные данные в репозиторий не кладём)."""
    cols = ["Store", "Date", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday",
            "StoreType", "Assortment", "CompetitionDistance", "CompetitionOpenSinceMonth",
            "CompetitionOpenSinceYear", "Promo2", "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]
    raw[raw["Date"] >= since][cols].to_csv(path, index=False)
