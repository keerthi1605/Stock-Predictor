import pytest
from fastapi.testclient import TestClient
import api.routes as routes
from main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def patch_finnhub(monkeypatch):
    class FakeFinnhubClient:
        def stock_candles(self, symbol, resolution, _from, to):
            n = 200
            close_prices = [100 + i * 0.5 for i in range(n)]
            return {"s": "ok", "c": close_prices, "t": list(range(n)), "o": close_prices, "h": close_prices, "l": close_prices}

        def quote(self, symbol):
            return {"c": 200.0, "h": 201, "l": 199, "o": 199.5, "pc": 198}

        def symbol_lookup(self, query):
            return {"count": 1, "result": [{"symbol": "AAPL", "description": "Apple Inc.", "type": "Common Stock", "exchange": "NASDAQ"}]}

    monkeypatch.setattr(routes, "finnhub_client", FakeFinnhubClient())


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert "status" in r.json()


def test_get_stock_data():
    payload = {"symbol": "AAPL", "period": "1y"}
    r = client.post("/api/v1/stock/data", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "prices" in data and isinstance(data["prices"], list)
    assert "current_price" in data


def test_predict_endpoint_lr():
    payload = {"symbol": "AAPL", "model_type": "lr", "days": 7}
    r = client.post("/api/v1/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "predicted_price" in data
    assert "confidence" in data
    assert "explanation" in data
