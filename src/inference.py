"""Инференс через ONNX Runtime (PyTorch в приложении не нужен).
Признаки считаются ТЕМ ЖЕ кодом (data.build_features), что и при обучении -> нет расхождения train/serve."""
import datetime as dt, json
from pathlib import Path
import numpy as np, onnxruntime as ort, pandas as pd
import data as D


class Forecaster:
    def __init__(self, onnx_path="models/model.onnx", pre_path="artifacts/preprocess.json",
                 history_path="data/history_tail.csv", keep=None):
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.pre = D.Preprocessor.from_json(pre_path)
        self.H = self.pre.H
        self.n_in = self.sess.get_inputs()[1].shape[1]     # сколько числовых признаков ждёт модель
        self.keep = keep if keep is not None else self._default_keep()
        h = pd.read_csv(history_path); h["Date"] = pd.to_datetime(h["Date"])
        self.hist = h
        self.stores = set(h["Store"].unique())
        self.first, self.last = h["Date"].min(), h["Date"].max()
        self.version = Path(onnx_path).name
        self._load_ensemble(Path(onnx_path).parent, Path(pre_path).parent)

    # ---------- ансамбль: MLP + N-BEATS (если файлы есть; иначе работает одна MLP) ----------
    def _load_ensemble(self, models_dir, art_dir):
        self.nb, self.need_days = [], 35
        meta_p = art_dir / "nbeats_meta.json"; files = sorted(models_dir.glob("nbeats_*.onnx"))
        if not (meta_p.exists() and files): return
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        self.nb = [(f.stem, ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"])) for f in files]
        m = json.load(open(meta_p)); self.meta = m; self.L = m["L"]; self.need_days = self.H + self.L
        self.uplift = {int(k): v for k, v in m["store_uplift"].items()}
        self.version = f"ensemble-{1 + len(self.nb)} (MLP + {len(self.nb)}×N-BEATS)"
        full = pd.date_range(self.first, self.last)               # календарная сетка: log-продажи (закрыто -> NaN) и акции
        self._y, self._p = {}, {}
        for s, g in self.hist.groupby("Store"):
            g = g.drop_duplicates("Date").set_index("Date").reindex(full)
            sales = pd.to_numeric(g.Sales, errors="coerce"); op = pd.to_numeric(g.Open, errors="coerce")
            self._y[s] = np.log1p(sales.where(op == 1)).to_numpy(np.float32)
            self._p[s] = pd.to_numeric(g.Promo, errors="coerce").to_numpy(np.float32)

    def _nb_inputs(self, store, d, promo_today, num_row):
        """Те же входы, что при обучении (train_nbeats.py): окно L дней продаж/акций строго не позднее d-H."""
        L, H, m = self.L, self.H, self.meta; y, p = self._y[store], self._p[store]
        pos = lambda day: (day - self.first).days
        ys = np.full(L, np.nan, np.float32); ps = np.zeros(L, np.float32)
        for k in range(L):                                         # k=0 — день d-H, дальше в прошлое; затем разворот
            i = pos(d - pd.Timedelta(days=H + k))
            if 0 <= i < len(y):
                ys[k] = y[i]; ps[k] = 0.0 if np.isnan(p[i]) else p[i]
        ys, ps = ys[::-1].copy(), ps[::-1].copy(); mask = ~np.isnan(ys)
        mean = float(np.nanmean(ys)) if mask.any() else m["stat"][0]
        yn = np.where(mask, ys - mean, 0).astype(np.float32)
        def pr(day):
            i = pos(day)
            return float(p[i]) if 0 <= i < len(p) and not np.isnan(p[i]) else np.nan
        z = np.array([pr(d - pd.Timedelta(days=7)), pr(d - pd.Timedelta(days=14)), pr(d + pd.Timedelta(days=1)), pr(d - pd.Timedelta(days=1)),
                      self.uplift.get(int(store), np.nan)], dtype=float)
        z = np.nan_to_num((z - np.array(m["z_mean"])) / np.array(m["z_std"]), nan=0.0).astype(np.float32)
        seq = np.concatenate([yn, ps, mask.astype(np.float32)])[None]
        ex = np.concatenate([num_row.ravel(), z, [(mean - m["stat"][0]) / m["stat"][1]]]).astype(np.float32)[None]
        return seq, ex, mean

    def _default_keep(self):
        cols = self.pre.cols
        if self.n_in == len(cols): return list(range(len(cols)))
        return [i for i, c in enumerate(cols) if not c.startswith(D.HISTORY_FEATS_PREFIX)]

    def validate(self, store, date):
        if store not in self.stores: raise ValueError(f"Неизвестный магазин {store}")
        d = pd.Timestamp(date)
        if d < self.first + pd.Timedelta(days=self.need_days): raise ValueError(f"Дата слишком ранняя: нужна история {self.need_days} дн.")
        if d > self.last + pd.Timedelta(days=self.H): raise ValueError(f"Дата {d.date()} дальше горизонта: история заканчивается {self.last.date()}, горизонт {self.H} дн.")
        return d

    def predict(self, store, date, promo=None, state_holiday=None, school_holiday=None):
        """Прогноз продаж магазина на дату `date` по истории не позднее date-H."""
        d = self.validate(int(store), date)
        h = self.hist[(self.hist.Store == store) & (self.hist.Date <= d - pd.Timedelta(days=self.H))].copy()
        row = self.hist[(self.hist.Store == store) & (self.hist.Date == d)]
        if len(row) and row.Open.iloc[0] == 0:      # магазин в этот день закрыт (воскресенье, праздник) — прогноз не строим
            return {"store": int(store), "date": str(d.date()), "forecast": 0.0, "closed": True, "inference_ms": 0.0, "model": self.version}
        base = (row if len(row) else h.tail(1)).iloc[0].copy()
        base["Date"], base["Sales"], base["Open"] = d, np.nan, 1       # будущий день: продаж нет, магазин открыт
        if promo is not None: base["Promo"] = int(promo)
        if state_holiday is not None: base["StateHoliday"] = str(state_holiday)
        if school_holiday is not None: base["SchoolHoliday"] = int(school_holiday)
        frame = pd.concat([h, base.to_frame().T], ignore_index=True)
        frame["Date"] = pd.to_datetime(frame["Date"])
        for c in ("Store", "Sales", "Open", "Promo", "SchoolHoliday", "CompetitionDistance", "CompetitionOpenSinceMonth",
                  "CompetitionOpenSinceYear", "Promo2", "Promo2SinceWeek", "Promo2SinceYear"):
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
        frame["Store"] = frame["Store"].astype(int)
        f = D.build_features(frame, self.H)
        f = f[f.Date == d]
        cat, num = self.pre.transform_nn(f)
        t0 = pd.Timestamp.now()
        numk = num[:, self.keep]
        members = {self.version if not self.nb else "mlp": float(np.expm1(self.sess.run(None, {"cat": cat, "num": numk})[0][0]))}
        if self.nb:
            pt = int(base["Promo"]) if not pd.isna(base["Promo"]) else 0
            seq, ex, mean = self._nb_inputs(int(store), d, pt, numk)
            for name, sess in self.nb:
                members[name] = float(np.expm1(sess.run(None, {"cat": cat, "seq": seq, "ex": ex})[0][0] + mean))
        ms = (pd.Timestamp.now() - t0).total_seconds() * 1000
        res = {"store": int(store), "date": str(d.date()), "forecast": float(np.mean(list(members.values()))), "inference_ms": round(ms, 3),
               "model": self.version, "closed": False}
        if self.nb: res["members"] = {k: round(v, 1) for k, v in members.items()}
        return res

    def actual(self, store, date):
        r = self.hist[(self.hist.Store == store) & (self.hist.Date == pd.Timestamp(date))]
        return float(r.Sales.iloc[0]) if len(r) and r.Open.iloc[0] == 1 else None
