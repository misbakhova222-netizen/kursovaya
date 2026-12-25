"""Экспорт лучшей модели в ONNX (opset 17, динамическая ось batch) + проверка эквивалентности + latency.
Запуск: python src/export_onnx.py [--ckpt models/best.pt]"""
import argparse, json, time
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, torch
from model import MLP

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="models/best.pt"); ap.add_argument("--out", default="models/model.onnx")
a = ap.parse_args()
ck = torch.load(a.ckpt, map_location="cpu")
e = ck["exp"]
model = MLP(ck["n_stores"], ck["n_num"], e["emb"], e["hidden"], e["dropout"], e["batchnorm"])
model.load_state_dict(ck["state"]); model.eval()                    # eval(): BatchNorm/Dropout в режиме инференса
cat = torch.zeros(1, 6, dtype=torch.long); num = torch.randn(1, ck["n_num"])
kw = dict(input_names=["cat", "num"], output_names=["log_sales"], opset_version=17,
          dynamic_axes={"cat": {0: "batch"}, "num": {0: "batch"}, "log_sales": {0: "batch"}}, do_constant_folding=True)
try:
    torch.onnx.export(model, (cat, num), a.out, dynamo=False, **kw)   # классический экспортёр: стабильно держит opset 17
except TypeError:
    torch.onnx.export(model, (cat, num), a.out, **kw)
m = onnx.load(a.out); onnx.checker.check_model(m)
opset = [o.version for o in m.opset_import if o.domain in ("", "ai.onnx")][0]
meta = {"model": ck["name"], "target": "log1p(Sales); sales = expm1(output)", "inputs": "cat[B,6] int64 (Store-1, DayOfWeek, StoreType, Assortment, StateHoliday, Month); num[B,n] float32 (стандартизовано по train)",
        "preprocessing": "artifacts/preprocess.json", "postprocessing": "np.expm1"}
for k, v in meta.items():
    p = m.metadata_props.add(); p.key, p.value = k, v
onnx.save(m, a.out)

# ---- эквивалентность PyTorch и ONNX Runtime на батчах разного размера ----
sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
rng = np.random.default_rng(0); max_diff = 0.0; sizes = {}
for B in (1, 3, 32, 1000):
    c = np.stack([rng.integers(0, ck["n_stores"], B), rng.integers(0, 7, B), rng.integers(0, 4, B),
                  rng.integers(0, 3, B), rng.integers(0, 4, B), rng.integers(0, 12, B)], 1).astype(np.int64)
    x = rng.normal(size=(B, ck["n_num"])).astype(np.float32)
    with torch.no_grad(): t = model(torch.from_numpy(c), torch.from_numpy(x)).numpy()
    o = sess.run(None, {"cat": c, "num": x})[0]
    d = float(np.abs(t - o).max()); sizes[B] = d; max_diff = max(max_diff, d)
assert max_diff < 1e-3, f"ONNX и PyTorch расходятся: {max_diff}"

# ---- latency (CPU, 1 поток; прогрев 100, замер 1000 прогонов) ----
def bench(B, n=1000, warm=100):
    c = np.zeros((B, 6), np.int64); x = rng.normal(size=(B, ck["n_num"])).astype(np.float32)
    for _ in range(warm): sess.run(None, {"cat": c, "num": x})
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); sess.run(None, {"cat": c, "num": x}); ts.append((time.perf_counter() - t0) * 1000)
    return {f"p{q}_ms": round(float(np.percentile(ts, q)), 3) for q in (50, 95, 99)}
so = ort.SessionOptions(); so.intra_op_num_threads = 1
sess = ort.InferenceSession(a.out, so, providers=["CPUExecutionProvider"])
rep = {"opset": opset, "size_MB": round(Path(a.out).stat().st_size / 1e6, 3), "max_abs_diff": max_diff,
       "diff_by_batch": sizes, "latency_cpu_batch1": bench(1), "latency_cpu_batch1115": bench(1115, 300, 30),
       "runs": 1000, "warmup": 100, "onnxruntime": ort.__version__, "torch": torch.__version__}
Path("reports").mkdir(exist_ok=True); json.dump(rep, open("reports/onnx_report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
