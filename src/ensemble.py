import json, numpy as np, torch, lightgbm as lgb, sys
sys.path.insert(0,"src")
import data as D
from model import MLP
H = json.load(open("artifacts/preprocess.json"))["H"]
df = D.build_features(D.load_raw("data"), H); tr, va, te = D.split(df)
pre = D.Preprocessor.from_json("artifacts/preprocess.json"); ck = torch.load("models/best.pt", map_location="cpu"); e = ck["exp"]
net = MLP(ck["n_stores"], ck["n_num"], e["emb"], e["hidden"], e["dropout"], e["batchnorm"]); net.load_state_dict(ck["state"]); net.eval()
bst = lgb.Booster(model_file="models/lgb.txt")
def preds(d):
    c, x = pre.transform_nn(d)
    with torch.no_grad(): a = np.expm1(net(torch.from_numpy(c), torch.from_numpy(x[:, ck["keep"]])).numpy())
    return a, np.expm1(bst.predict(d[D.CAT_COLS + D.num_cols(H)]))
w = lambda y,p: np.abs(y-p).sum()/y.sum()*100
rm = lambda y,p: float(np.sqrt(np.mean((y-p)**2)))
pv = preds(va); pt = preds(te); yv=va.Sales.to_numpy(float); yt=te.Sales.to_numpy(float)
best = min(np.arange(0,1.01,.1), key=lambda a: w(yv, a*pv[0]+(1-a)*pv[1]))
print("w_nn", best, "val", w(yv,best*pv[0]+(1-best)*pv[1]))
for a in (0,best,1): p=a*pt[0]+(1-a)*pt[1]; print(a, "test WAPE", round(w(yt,p),3), "RMSE", round(rm(yt,p),1))
