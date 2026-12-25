"""Экспорт N-BEATS-моделей ансамбля в ONNX (opset 17, динамическая ось batch) + проверка эквивалентности + latency.
Запуск (после train_nbeats.py и export_onnx.py):  python src/export_ensemble.py"""
import glob, json, os, time
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, torch
from nbeats_model import L, NBeatsX

ck = torch.load("models/best.pt", map_location="cpu"); e = ck["exp"]
n_ex = ck["n_num"] + 5 + 1                                        # числовые + 5 доп. признаков + уровень окна
rng = np.random.default_rng(0); rep = {"models": {}, "opset": 17}
for path in sorted(glob.glob("models/nbeats_*.pt")):
    name = Path(path).stem; w = torch.load(path, map_location="cpu")
    net = NBeatsX(ck["n_stores"], n_ex, e["emb"], 3, 256, 0.0); net.load_state_dict(w["state"]); net.eval()
    out = f"models/{name}.onnx"
    c0, s0, x0 = torch.zeros(1, 6, dtype=torch.long), torch.randn(1, 3 * L), torch.randn(1, n_ex)
    kw = dict(input_names=["cat", "seq", "ex"], output_names=["residual_log_sales"], opset_version=17, do_constant_folding=True,
              dynamic_axes={"cat": {0: "batch"}, "seq": {0: "batch"}, "ex": {0: "batch"}, "residual_log_sales": {0: "batch"}})
    try: torch.onnx.export(net, (c0, s0, x0), out, dynamo=False, **kw)
    except TypeError: torch.onnx.export(net, (c0, s0, x0), out, **kw)
    onnx.checker.check_model(onnx.load(out))
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"]); diffs = {}
    for B in (1, 3, 32, 1000):
        c = np.stack([rng.integers(0, ck["n_stores"], B), rng.integers(0, 7, B), rng.integers(0, 4, B), rng.integers(0, 3, B), rng.integers(0, 4, B), rng.integers(0, 12, B)], 1).astype(np.int64)
        s = rng.normal(size=(B, 3 * L)).astype(np.float32); x = rng.normal(size=(B, n_ex)).astype(np.float32)
        with torch.no_grad(): t = net(torch.from_numpy(c), torch.from_numpy(s), torch.from_numpy(x)).numpy()
        diffs[B] = float(np.abs(t - sess.run(None, {"cat": c, "seq": s, "ex": x})[0]).max())
    assert max(diffs.values()) < 1e-3, f"{name}: ONNX и PyTorch расходятся {diffs}"
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; sess = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
    c = np.zeros((1, 6), np.int64); s = rng.normal(size=(1, 3 * L)).astype(np.float32); x = rng.normal(size=(1, n_ex)).astype(np.float32); ts = []
    for i in range(1100):
        t0 = time.perf_counter(); sess.run(None, {"cat": c, "seq": s, "ex": x}); ts.append((time.perf_counter() - t0) * 1000)
    ts = ts[100:]
    rep["models"][name] = {"size_MB": round(Path(out).stat().st_size / 1e6, 3), "max_abs_diff": max(diffs.values()), "diff_by_batch": diffs,
                           **{f"p{q}_ms": round(float(np.percentile(ts, q)), 3) for q in (50, 95, 99)}}
    print(name, rep["models"][name])
rep["runs"], rep["warmup"] = 1000, 100
Path("reports").mkdir(exist_ok=True); json.dump(rep, open("reports/onnx_ensemble_report.json", "w"), indent=1)
