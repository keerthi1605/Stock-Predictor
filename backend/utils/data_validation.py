from pydantic import BaseModel, validator
from typing import List

class ValidationError(Exception):
    pass

def validate_symbol(symbol: str) -> bool:
    if not symbol or not isinstance(symbol, str):
        return False
    return symbol.isalnum() and len(symbol) <= 5

def validate_period(period: str) -> bool:
    valid_periods = ['1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'max']
    return period in valid_periods

def validate_prediction_days(days: int) -> bool:
    return isinstance(days, int) and 1 <= days <= 365

def clean_price_data(prices: List[float]) -> List[float]:
    if not prices:
        raise ValidationError("Empty price data")
    
    # Remove None values and zeros
    prices = [p for p in prices if p is not None and p > 0]
    
    # Remove outliers (simple IQR method)
    q1 = np.percentile(prices, 25)
    q3 = np.percentile(prices, 75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    return [p for p in prices if lower_bound <= p <= upper_bound]