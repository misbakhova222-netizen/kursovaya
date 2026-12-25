"""Доверительные интервалы WAPE: кластерный bootstrap по магазинам (300 повторов), сравнение нейросети и LightGBM.
Запуск: python src/bootstrap_ci.py   (после train_lgb.py и train_nn.py)"""
import json
import numpy as np, pandas as pd, torch, lightgbm as lgb
import data as D
from model import MLP
H = json.load(open("artifacts/preprocess.json"))["H"]
raw = D.load_raw("data"); df = D.build_features(raw, H); tr, va, te = D.split(df)
pre = D.Preprocessor.from_json("artifacts/preprocess.json"); ck = torch.load("models/best.pt", map_location="cpu"); e = ck["exp"]
net = MLP(ck["n_stores"], ck["n_num"], e["emb"], e["hidden"], e["dropout"], e["batchnorm"]); net.load_state_dict(ck["state"]); net.eval()
c, x = pre.transform_nn(te)
with torch.no_grad(): p_nn = np.expm1(net(torch.from_numpy(c), torch.from_numpy(x[:, ck["keep"]])).numpy())
bst = lgb.Booster(model_file="models/lgb.txt"); p_gb = np.expm1(bst.predict(te[D.CAT_COLS + D.num_cols(H)]))
y = te.Sales.to_numpy(float)
g = pd.DataFrame({"s": te.Store.to_numpy(), "y": y, "e_nn": np.abs(y - p_nn), "e_gb": np.abs(y - p_gb)}).groupby("s").sum()
rng = np.random.default_rng(42); n = len(g); res = []
for _ in range(300):
    i = rng.integers(0, n, n); s = g.iloc[i].sum(); res.append((s.e_nn / s.y * 100, s.e_gb / s.y * 100))
r = np.array(res); lo = lambda a: float(np.percentile(a, 2.5)); hi = lambda a: float(np.percentile(a, 97.5))
out = {"nn_wape": float(g.e_nn.sum() / g.y.sum() * 100), "nn_ci95": [lo(r[:, 0]), hi(r[:, 0])],
       "lgb_wape": float(g.e_gb.sum() / g.y.sum() * 100), "lgb_ci95": [lo(r[:, 1]), hi(r[:, 1])],
       "diff_nn_minus_lgb_pp": float((g.e_nn.sum() - g.e_gb.sum()) / g.y.sum() * 100), "diff_ci95": [lo(r[:, 0] - r[:, 1]), hi(r[:, 0] - r[:, 1])],
       "n_stores": int(n), "bootstrap_repeats": 300}
json.dump(out, open("reports/bootstrap_ci.json", "w"), indent=1); print(json.dumps(out, indent=1))
