import json
import os
import pytest
from fastapi.testclient import TestClient
from main import app
import api.routes as routes

client = TestClient(app)
GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden")
os.makedirs(GOLDEN_DIR, exist_ok=True)


def test_prediction_matches_golden(monkeypatch):
    class FakeFinnhub:
        def stock_candles(self, symbol, resolution, _from, to):
            n = 200
            close_prices = [100 + i * 0.3 for i in range(n)]
            return {"s": "ok", "c": close_prices, "t": list(range(n)), "o": close_prices, "h": close_prices, "l": close_prices}

        def quote(self, symbol):
            return {"c": 160.0}

        def symbol_lookup(self, query):
            return {"count": 1, "result": [{"symbol": "AAPL", "description": "Apple Inc.", "type": "Common Stock", "exchange": "NASDAQ"}]}

    monkeypatch.setattr(routes, "finnhub_client", FakeFinnhub())

    payload = {"symbol": "AAPL", "model_type": "lr", "days": 7}
    r = client.post("/api/v1/predict", json=payload)
    assert r.status_code == 200
    out = r.json()

    golden_file = os.path.join(GOLDEN_DIR, "predict_aapl_lr_7.json")
    if not os.path.exists(golden_file):
        with open(golden_file, "w") as f:
            json.dump(out, f, indent=2)
        pytest.skip("Golden file created; re-run tests to verify regression.")
    else:
        with open(golden_file, "r") as f:
            golden = json.load(f)
        assert out["predicted_price"] == pytest.approx(golden["predicted_price"], rel=1e-3)
