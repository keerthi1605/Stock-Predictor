import pytest
from models.prediction_models import LinearRegressionModel, MovingAverageModel


def make_linear_series(start=100.0, slope=0.5, n=200):
    return [start + i * slope for i in range(n)]


def test_linear_regression_model_predicts_in_direction():
    data = make_linear_series(start=50.0, slope=1.0, n=200)
    model = LinearRegressionModel()
    model.train(data)
    pred = model.predict(10)
    assert isinstance(pred, float)
    # For a positive slope, predicted price should be >= last price
    assert pred >= data[-1] - 1e-6
    conf = model.get_confidence()
    assert 0.0 <= conf <= 1.0


def test_moving_average_model_predicts_reasonably():
    data = make_linear_series(start=100, slope=0.2, n=250)
    model = MovingAverageModel()
    model.train(data)
    pred = model.predict(5)
    assert isinstance(pred, float)
    conf = model.get_confidence()
    assert 0.0 <= conf <= 1.0
