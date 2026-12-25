"""Обучение нейросетей (PyTorch). Запуск: python src/train_nn.py --config configs/train.yaml [--only exp2_mlp_bn]
Все эксперименты логируются в reports/experiments.csv и reports/curves_<exp>.csv, лучшая модель (по VAL) -> models/best.pt.
Тест используется ОДИН раз — для финальной таблицы; никаких подгонок под тест."""
import argparse, copy, json, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, yaml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data as D, metrics as M
from model import MLP


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)       # на Mac без CUDA/MPS-seed не падаем


def get_device():
    if torch.backends.mps.is_available(): return torch.device("mps")   # Apple M4
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def loader(cat, num, y, bs, shuffle):
    ds = torch.utils.data.TensorDataset(torch.from_numpy(cat), torch.from_numpy(num), torch.from_numpy(y.astype(np.float32)))
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle)


@torch.no_grad()
def predict(model, cat, num, dev, bs=8192):
    model.eval(); out = []
    for i in range(0, len(cat), bs):
        out.append(model(torch.from_numpy(cat[i:i+bs]).to(dev), torch.from_numpy(num[i:i+bs]).to(dev)).cpu().numpy())
    return np.concatenate(out)


def run(name, e, cfg, data, dev):
    set_seed(cfg["seed"])
    cols = data["cols"]
    keep = [i for i, c in enumerate(cols) if not (e.get("drop_history") and c.startswith(D.HISTORY_FEATS_PREFIX))]
    (ctr, ntr, ytr), (cva, nva, yva), (cte, nte, yte) = data["tr"], data["va"], data["te"]
    ntr, nva, nte = ntr[:, keep], nva[:, keep], nte[:, keep]
    model = MLP(data["n_stores"], len(keep), e["emb"], e["hidden"], e["dropout"], e["batchnorm"], float(ytr.mean())).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    crit = nn.MSELoss() if e["loss"] == "mse" else nn.HuberLoss(delta=1.0)
    opt = torch.optim.Adam(model.parameters(), lr=e["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    tl, vl = loader(ctr, ntr, ytr, cfg["batch_size"], True), loader(cva, nva, yva, cfg["batch_size"], False)
    best, best_w, bad, log, t0 = 1e9, None, 0, [], time.time()
    for ep in range(1, cfg["epochs"] + 1):
        model.train(); s = n = 0
        for c, x, y in tl:
            c, x, y = c.to(dev), x.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(model(c, x), y); loss.backward(); opt.step()
            s += loss.item() * len(y); n += len(y)
        model.eval(); vs = vn = 0
        with torch.no_grad():
            for c, x, y in vl:
                c, x, y = c.to(dev), x.to(dev), y.to(dev); vs += crit(model(c, x), y).item() * len(y); vn += len(y)
        trl, val = s / n, vs / vn; sched.step(val)
        log.append({"epoch": ep, "train_loss": trl, "val_loss": val, "lr": opt.param_groups[0]["lr"]})
        print(f"[{name}] ep {ep:02d} train {trl:.4f} val {val:.4f}")
        if val < best - 1e-5:
            best, bad = val, 0
            best_w = copy.deepcopy(model.state_dict())       # deepcopy! (state_dict().copy() — неглубокая копия, лучшие веса «затираются»)
        else:
            bad += 1
            if bad >= cfg["patience"]: print("early stopping"); break
    model.load_state_dict(best_w)
    train_time = time.time() - t0
    pd.DataFrame(log).to_csv(f"reports/curves_{name}.csv", index=False)
    # метрики в штуках
    pv, pt = np.expm1(predict(model, cva, nva, dev)), np.expm1(predict(model, cte, nte, dev))
    k = float(np.expm1(yva).sum() / pv.sum())                  # калибровка ТОЛЬКО по валидации
    mv, mt, mtc = M.basic(np.expm1(yva), pv), M.basic(np.expm1(yte), pt), M.basic(np.expm1(yte), pt * k)
    row = {"experiment": name, "params": n_par, "hidden": str(e["hidden"]), "dropout": e["dropout"], "bn": e["batchnorm"],
           "loss": e["loss"], "lr": e["lr"], "epochs_run": len(log), "best_val_loss": best, "train_time_s": round(train_time),
           **{f"val_{k_}": v for k_, v in mv.items()}, **{f"test_{k_}": v for k_, v in mt.items()},
           "test_WAPE_calibrated_%": mtc["WAPE_%"], "calib_factor": k}
    torch.save({"state": {k_: v.cpu() for k_, v in model.state_dict().items()}, "exp": e, "name": name, "keep": keep,
                "n_stores": data["n_stores"], "n_num": len(keep)}, f"models/{name}.pt")
    return row, pt, log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--only", default=None); ap.add_argument("--data_dir", default=None); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); H = cfg["horizon"]
    for d in ("reports", "models", "artifacts"): Path(d).mkdir(exist_ok=True)
    dev = get_device(); print("device:", dev)
    raw = D.load_raw(a.data_dir or cfg["data_dir"])
    df = D.build_features(raw, H)
    tr, va, te = D.split(df)
    pre = D.Preprocessor(H).fit(tr)                      # статистики считаются только по train
    pre.to_json("artifacts/preprocess.json")
    D.make_history_tail(raw, "data/history_tail.csv")
    data = {"cols": pre.cols, "n_stores": pre.n_stores}
    for k, d in (("tr", tr), ("va", va), ("te", te)):
        c, x = pre.transform_nn(d); data[k] = (c, x, np.log1p(d.Sales.to_numpy(float)))
    print(f"train={len(tr)} val={len(va)} test={len(te)}")
    rows, best = [], None
    for name, e in cfg["experiments"].items():
        if a.only and name != a.only: continue
        row, pt, log = run(name, e, cfg, data, dev); rows.append(row)
        if best is None or row["val_WAPE_%"] < best["val_WAPE_%"]: best = row
        pd.DataFrame(rows).to_csv("reports/experiments.csv", index=False)
    print(pd.DataFrame(rows)[["experiment", "params", "val_WAPE_%", "test_WAPE_%", "test_RMSE", "test_Bias", "train_time_s"]].to_string())
    # лучший по ВАЛИДАЦИИ -> best.pt
    import shutil; shutil.copy(f"models/{best['experiment']}.pt", "models/best.pt")
    json.dump({"best": best["experiment"], "horizon": H}, open("reports/best.json", "w"))
    # кривые обучения
    fig, ax = plt.subplots(1, len(rows), figsize=(5 * len(rows), 3.6), squeeze=False)
    for i, r in enumerate(rows):
        c = pd.read_csv(f"reports/curves_{r['experiment']}.csv")
        ax[0, i].plot(c.epoch, c.train_loss, label="train"); ax[0, i].plot(c.epoch, c.val_loss, label="val")
        ax[0, i].set_yscale("log"); ax[0, i].set_title(f"{r['experiment']} ({r['loss']})"); ax[0, i].set_xlabel("эпоха"); ax[0, i].legend(); ax[0, i].grid(alpha=.3)
    plt.tight_layout(); plt.savefig("reports/learning_curves.png", dpi=200)
    print("лучшая по val:", best["experiment"])

if __name__ == "__main__":
    main()
