"""FastAPI-сервис. Запуск: uvicorn src.api:app --host 0.0.0.0 --port 8000  (из корня проекта; src в PYTHONPATH)"""
import logging, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from inference import Forecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")
app = FastAPI(title="Rossmann demand forecast (ONNX Runtime)", version="1.0.0")
fc = Forecaster(os.getenv("MODEL_PATH", "models/model.onnx"), os.getenv("PRE_PATH", "artifacts/preprocess.json"),
                os.getenv("HISTORY_PATH", "data/history_tail.csv"))


class Req(BaseModel):
    store: int = Field(..., ge=1, le=1115, description="ID магазина")
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="Дата прогноза YYYY-MM-DD")
    promo: int | None = Field(None, ge=0, le=1)
    state_holiday: str | None = Field(None, pattern="^[0abc]$")
    school_holiday: int | None = Field(None, ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok", "model": fc.version, "horizon_days": fc.H,
            "history": [str(fc.first.date()), str(fc.last.date())]}


@app.post("/predict")
def predict(r: Req):
    try:
        res = fc.predict(r.store, r.date, r.promo, r.state_holiday, r.school_holiday)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    log.info("predict store=%s date=%s ms=%s", r.store, r.date, res["inference_ms"])   # без персональных данных
    res["actual"] = fc.actual(r.store, r.date)
    return res
