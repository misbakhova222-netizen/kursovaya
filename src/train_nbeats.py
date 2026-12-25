"""N-BEATS с внешними признаками (NBEATSx) + нейросетевой ансамбль, сравнение с LightGBM.
Тема 12 допускает N-BEATS/TFT: сеть читает окно последних L дней продаж и акций НАПРЯМУЮ (а не только готовые лаги).
Запуск (после train_lgb.py и train_nn.py):  python src/train_nbeats.py
Результат: reports/nbeats_runs.csv, reports/ensemble_nn.json, models/nbeats_*.pt, artifacts/nbeats_meta.json"""
import copy, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
import data as D
from model import MLP
from nbeats_model import L, CATS, CARD, EXTRA, Block, NBeatsX

torch.set_num_threads(int(os.getenv("THREADS", "2"))); H = 7
CONFIGS = [  # имя, seed, dropout, weight_decay, lr
    ("nbeats_a", 42, 0.1, 0.0, 1e-3), ("nbeats_b", 42, 0.3, 0.01, 5e-4), ("nbeats_c", 43, 0.3, 0.01, 5e-4)]

# ---------- данные ----------
raw = D.load_raw("data"); df = D.build_features(raw, H); tr, va, te = D.split(df)
pre = D.Preprocessor.from_json("artifacts/preprocess.json")
ck = torch.load("models/best.pt", map_location="cpu"); e = ck["exp"]
r = raw.copy(); r["y"] = np.log1p(r.Sales.where(r.Open == 1))
idx = pd.date_range(r.Date.min(), r.Date.max())
ywide = r.pivot_table(index="Date", columns="Store", values="y", aggfunc="first", dropna=False).reindex(idx)
pwide = r.pivot_table(index="Date", columns="Store", values="Promo", aggfunc="first", dropna=False).reindex(idx)
Yw, Pw = ywide.to_numpy(np.float32), pwide.fillna(0).to_numpy(np.float32)
scol = {s: i for i, s in enumerate(ywide.columns)}; d0 = ywide.index[0]
f = {"promo_m7": pwide.shift(7), "promo_m14": pwide.shift(14), "promo_next": pwide.shift(-1), "promo_prev": pwide.shift(1)}
ext = pd.concat({k: v.stack(future_stack=True) for k, v in f.items()}, axis=1); ext.index.names = ["Date", "Store"]; ext = ext.reset_index()
tr, va, te = [d.merge(ext, on=["Date", "Store"], how="left") for d in (tr, va, te)]
g = tr.assign(ls=np.log1p(tr.Sales)).groupby(["Store", "Promo"]).ls.mean().unstack()
up = (g[1] - g[0]).rename("store_uplift").reset_index()
tr, va, te = [d.merge(up, on="Store", how="left") for d in (tr, va, te)]
yv, yt = va.Sales.to_numpy(float), te.Sales.to_numpy(float)
wape = lambda y, p: float(np.abs(y - p).sum() / y.sum() * 100); rmse = lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)))


def windows(d):
    ti = (d.Date - d0).dt.days.to_numpy(); si = d.Store.map(scol).to_numpy(); n = len(d)
    Y = np.empty((n, L), np.float32); Pp = np.empty((n, L), np.float32)
    for k in range(L):
        j = ti - H - k; bad = j < 0; jj = np.where(bad, 0, j)
        a = Yw[jj, si]; a[bad] = np.nan; Y[:, k] = a; Pp[:, k] = np.where(bad, 0, Pw[jj, si])
    Y, Pp = Y[:, ::-1].copy(), Pp[:, ::-1].copy()                     # старые -> новые; ничего позже t-H
    m = ~np.isnan(Y); cnt = m.sum(1)
    return Y, Pp, m, np.where(cnt > 0, np.nansum(Y, 1) / np.maximum(cnt, 1), np.nan)


def build(d, stat=None, zs=None):
    Y, Pp, m, mean = windows(d)
    if stat is None: stat = (float(np.nanmean(mean)), float(np.nanstd(mean)))
    mean = np.where(np.isnan(mean), stat[0], mean).astype(np.float32)
    Yn = np.where(m, Y - mean[:, None], 0).astype(np.float32)           # окно относительно собственного уровня
    c, x = pre.transform_nn(d); x = x[:, ck["keep"]].astype(np.float32); z = d[EXTRA].astype(float)
    if zs is None: zs = (z.mean(), z.std() + 1e-6)
    z = ((z - zs[0]) / zs[1]).fillna(0).to_numpy(np.float32)
    ex = np.hstack([x, z, ((mean - stat[0]) / stat[1])[:, None].astype(np.float32)])
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    return (T(c), T(np.hstack([Yn, Pp, m.astype(np.float32)])), T(ex), T(mean)), stat, zs


(Ctr, Str, Etr, Mtr), stat, zs = build(tr); Dva, _, _ = build(va, stat, zs); Dte, _, _ = build(te, stat, zs)
# параметры предобработки N-BEATS нужны сервису: сохраняем рядом с моделями
json.dump({"L": L, "H": H, "stat": list(stat), "extra": EXTRA, "z_mean": [float(v) for v in zs[0][EXTRA]], "z_std": [float(v) for v in zs[1][EXTRA]],
           "store_uplift": {int(k): float(v) for k, v in up.set_index("Store").store_uplift.items()}, "members": [c[0] for c in CONFIGS]},
          open("artifacts/nbeats_meta.json", "w"), indent=1)
if os.getenv("META_ONLY"): sys.exit(0)
ytr = torch.tensor(np.log1p(tr.Sales.to_numpy()), dtype=torch.float32); yva = torch.tensor(np.log1p(va.Sales.to_numpy()), dtype=torch.float32)


def predict(net, data):
    net.eval(); C, S, E, M = data; o = []
    with torch.no_grad():
        for i in range(0, len(C), 8192): o.append(net(C[i:i + 8192], S[i:i + 8192], E[i:i + 8192]))
    return (torch.cat(o) + M).numpy()


def train(name, seed, drop, wd, lr):
    torch.manual_seed(seed); np.random.seed(seed); t0 = time.time()
    net = NBeatsX(ck["n_stores"], Etr.shape[1], e["emb"], 3, 256, drop)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd); sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=2)
    best = (9e9, None, 0); n = len(ytr)
    for ep in range(30):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, 1024):
            b = perm[i:i + 1024]; opt.zero_grad(); l = ((net(Ctr[b], Str[b], Etr[b]) + Mtr[b] - ytr[b]) ** 2).mean(); l.backward(); opt.step()
        vl = float(((predict(net, Dva) - yva.numpy()) ** 2).mean()); sch.step(vl)
        print(f"[{name}] ep {ep + 1:02d} val_mse {vl:.5f}", flush=True)
        if vl < best[0]: best = (vl, copy.deepcopy(net.state_dict()), ep)
        elif ep - best[2] >= 5: print("early stopping"); break
    net.load_state_dict(best[1]); torch.save({"state": best[1], "L": L, "stat": stat, "name": name}, f"models/{name}.pt")
    pv, pt = np.expm1(predict(net, Dva)), np.expm1(predict(net, Dte))
    return pv, pt, {"model": name, "params": sum(p.numel() for p in net.parameters()), "best_epoch": best[2] + 1, "seed": seed, "dropout": drop,
                    "val_WAPE_%": wape(yv, pv), "test_WAPE_%": wape(yt, pt), "test_RMSE": rmse(yt, pt), "train_time_s": round(time.time() - t0)}


# ---------- MLP (exp2) и LightGBM для ансамбля и сравнения ----------
c_, x_ = pre.transform_nn(va); c2, x2 = pre.transform_nn(te)
mlp = MLP(ck["n_stores"], ck["n_num"], e["emb"], e["hidden"], e["dropout"], e["batchnorm"]); mlp.load_state_dict(ck["state"]); mlp.eval()
with torch.no_grad():
    f_ = lambda c, x: np.expm1(mlp(torch.from_numpy(c), torch.from_numpy(x[:, ck["keep"]])).numpy())
    mv, mt = f_(c_, x_), f_(c2, x2)
bst = lgb.Booster(model_file="models/lgb.txt"); cols = D.CAT_COLS + D.num_cols(H)
gv, gt = np.expm1(bst.predict(va[cols])), np.expm1(bst.predict(te[cols]))
runs = [{"model": "mlp_" + ck["name"], "params": None, "val_WAPE_%": wape(yv, mv), "test_WAPE_%": wape(yt, mt), "test_RMSE": rmse(yt, mt)}]
PV, PT = {"mlp": mv}, {"mlp": mt}
for cfg in CONFIGS:
    pv, pt, row = train(*cfg); runs.append(row); PV[cfg[0]], PT[cfg[0]] = pv, pt
runs.append({"model": "LightGBM (baseline)", "val_WAPE_%": wape(yv, gv), "test_WAPE_%": wape(yt, gt), "test_RMSE": rmse(yt, gt)})
nn_v, nn_t = np.mean(list(PV.values()), 0), np.mean(list(PT.values()), 0)
runs.append({"model": "НЕЙРОСЕТЕВОЙ АНСАМБЛЬ (MLP + N-BEATS x3)", "val_WAPE_%": wape(yv, nn_v), "test_WAPE_%": wape(yt, nn_t), "test_RMSE": rmse(yt, nn_t)})
pd.DataFrame(runs).to_csv("reports/nbeats_runs.csv", index=False, float_format="%.3f")

# доверительный интервал разности WAPE (кластерный bootstrap по магазинам)
gdf = pd.DataFrame({"s": te.Store.to_numpy(), "y": yt, "en": np.abs(yt - nn_t), "eg": np.abs(yt - gt)}).groupby("s").sum()
rng = np.random.default_rng(42); dif = []
for _ in range(300):
    s = gdf.iloc[rng.integers(0, len(gdf), len(gdf))].sum(); dif.append((s.en - s.eg) / s.y * 100)
out = {"ensemble": {"val_WAPE_%": wape(yv, nn_v), "test_WAPE_%": wape(yt, nn_t), "test_RMSE": rmse(yt, nn_t), "test_bias": float(np.mean(nn_t - yt))},
       "lightgbm": {"val_WAPE_%": wape(yv, gv), "test_WAPE_%": wape(yt, gt), "test_RMSE": rmse(yt, gt)},
       "test_WAPE_diff_ensemble_minus_lgb_pp": float(np.mean(dif)), "diff_ci95": [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))],
       "wins_on_val": bool(wape(yv, nn_v) < wape(yv, gv)), "wins_on_test": bool(wape(yt, nn_t) < wape(yt, gt)), "members": list(PT)}
json.dump(out, open("reports/ensemble_nn.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(out, indent=1, ensure_ascii=False))
np.save("reports/ensemble_test_pred.npy", nn_t)
