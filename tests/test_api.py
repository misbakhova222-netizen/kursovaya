import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
from fastapi.testclient import TestClient
import api

client = TestClient(api.app)
LAST = api.fc.last.date()


def test_health():
    r = client.get("/health"); assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_ok():
    r = client.post("/predict", json={"store": 1, "date": str(LAST)})
    assert r.status_code == 200
    j = r.json(); assert j["forecast"] > 0 and "inference_ms" in j


def test_bad_input_rejected():
    assert client.post("/predict", json={"store": -5, "date": "2015-07-01"}).status_code == 422
    assert client.post("/predict", json={"store": 1, "date": "не дата"}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", data="битый json", headers={"content-type": "application/json"}).status_code == 422


def test_date_beyond_horizon():
    assert client.post("/predict", json={"store": 1, "date": "2030-01-01"}).status_code == 422
