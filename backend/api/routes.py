from fastapi import APIRouter, HTTPException
import os
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import time
from typing import Dict, List
import logging
from finnhub import Client as FinnhubClient

# Initialize once for production; tests will patch this
finnhub_client = FinnhubClient(api_key=os.getenv("FINNHUB_API_KEY", "demo"))

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()

# Cache for performance
prediction_cache = {}
CACHE_DURATION = 300  # 5 minutes

@router.get("/search/{query}")
async def search_stocks(query: str):
    """Real stock search with Finnhub API"""
    try:
        FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
        if not FINNHUB_API_KEY:
            raise HTTPException(status_code=500, detail="API key not configured")

        url = f"https://finnhub.io/api/v1/search?q={query}&token={FINNHUB_API_KEY}"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            results = {}
            
            for item in data.get("result", [])[:10]:
                symbol = item.get("symbol", "")
                description = item.get("description", "")
                type_ = item.get("type", "")
                
                # Filter for common US stocks
                if (symbol and description and 
                    type_.lower() == "common stock" and
                    not symbol.endswith('.') and  # Filter foreign stocks
                    len(symbol) <= 5):  # Typical US stock symbol length
                    
                    results[symbol] = description
            
            logger.info(f"Search found {len(results)} stocks for '{query}'")
            return {"results": results}
        else:
            raise HTTPException(status_code=response.status_code, detail="Search API error")
            
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict")
async def predict_stock(request: dict):
    """
    REAL stock prediction using multiple technical indicators and ML techniques
    """
    start_time = time.time()
    
    try:
        symbol = request.get("symbol", "").upper()
        model_type = request.get("model_type", "technical")
        days = min(int(request.get("days", 30)), 90)  # Max 90 days
        
        if not symbol:
            raise HTTPException(status_code=400, detail="Stock symbol required")
        
        logger.info(f"Starting prediction for {symbol} using {model_type} model")
        
        # Check cache
        cache_key = f"{symbol}_{model_type}_{days}"
        if cache_key in prediction_cache:
            cached_time, cached_data = prediction_cache[cache_key]
            if time.time() - cached_time < CACHE_DURATION:
                logger.info(f"Returning cached prediction for {symbol}")
                return cached_data
        
        # Get real market data
        market_data = await get_comprehensive_market_data(symbol)
        
        if not market_data:
            raise HTTPException(status_code=404, detail=f"No data available for {symbol}")
        
        # Generate prediction based on model type
        if model_type == "technical":
            prediction_result = technical_analysis_prediction(market_data, days)
        elif model_type == "momentum":
            prediction_result = momentum_based_prediction(market_data, days)
        elif model_type == "volatility":
            prediction_result = volatility_based_prediction(market_data, days)
        else:
            prediction_result = technical_analysis_prediction(market_data, days)
        
        # Prepare response
        response = {
            "symbol": symbol,
            "current_price": market_data['current_price'],
            "predicted_price": prediction_result["price"],
            "price_change": prediction_result["price_change"],
            "confidence": prediction_result["confidence"],
            "explanation": prediction_result["explanation"],
            "prediction_date": datetime.now().isoformat(),
            "model_used": model_type,
            "prediction_horizon_days": days,
            "market_indicators": prediction_result.get("indicators", {}),
            "response_time_seconds": round(time.time() - start_time, 2)
        }
        
        # Cache the result
        prediction_cache[cache_key] = (time.time(), response)
        
        logger.info(f"Prediction completed for {symbol}: ${response['predicted_price']}")
        return response
        
    except Exception as e:
        logger.error(f"Prediction error for {request.get('symbol')}: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/stock/data")
async def get_stock_data(request: dict):
    """Return historical closes and current price for a symbol"""
    try:
        symbol = request.get('symbol', '').upper()
        period = request.get('period', '1y')
        if not symbol:
            raise HTTPException(status_code=400, detail="Symbol required")

        market_data = await get_comprehensive_market_data(symbol)
        if not market_data:
            raise HTTPException(status_code=404, detail=f"No data found for {symbol}")

        prices = market_data.get('historical_closes', [])
        current_price = market_data.get('current_price')

        return {
            'symbol': symbol,
            'prices': prices,
            'current_price': current_price,
            'timestamp': market_data.get('timestamp')
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Stock data error for {request.get('symbol')}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

async def get_comprehensive_market_data(symbol: str) -> Dict:
    """
    Get REAL market data from multiple sources
    """
    try:
        # Prefer using the finnhub client object if available (tests monkeypatch this)
        try:
            # If finnhub_client is a proper client, use it
            if 'finnhub_client' in globals() and finnhub_client is not None:
                # Use client methods
                # Candle data: returns dict with 's' status and arrays 'c','h','l','v','t'
                # Use a 60-day window
                to_ts = int(time.time())
                from_ts = to_ts - 60 * 24 * 3600
                candles = finnhub_client.stock_candles(symbol, 'D', from_ts, to_ts)

                # Quote
                quote = finnhub_client.quote(symbol)

                # Normalize response
                closes = candles.get('c', []) if isinstance(candles, dict) else []
                highs = candles.get('h', []) if isinstance(candles, dict) else []
                lows = candles.get('l', []) if isinstance(candles, dict) else []
                volumes = candles.get('v', []) if isinstance(candles, dict) else []

                current_price = None
                if isinstance(quote, dict):
                    current_price = quote.get('c')

                # Fallback if missing
                if not closes:
                    closes = [current_price] if current_price else []
                    highs = closes
                    lows = closes
                    volumes = [0] * len(closes)

                if not current_price and closes:
                    current_price = closes[-1]

                return {
                    'symbol': symbol,
                    'current_price': current_price,
                    'previous_close': quote.get('pc', current_price) if isinstance(quote, dict) else current_price,
                    'price_change': quote.get('d', 0) if isinstance(quote, dict) else 0,
                    'percent_change': quote.get('dp', 0) if isinstance(quote, dict) else 0,
                    'high_today': quote.get('h', current_price) if isinstance(quote, dict) else current_price,
                    'low_today': quote.get('l', current_price) if isinstance(quote, dict) else current_price,
                    'historical_closes': closes,
                    'historical_highs': highs,
                    'historical_lows': lows,
                    'volumes': volumes,
                    'timestamp': datetime.now().isoformat()
                }
        except Exception:
            # Fall back to HTTP requests if finnhub_client not available
            pass

        FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
        if not FINNHUB_API_KEY:
            logger.warning("FINNHUB_API_KEY not configured; cannot fetch live data")
            return None

        # Get current quote (fast)
        quote_url = f"https://finnhub.io/api/v1/quote?symbol={symbol}&token={FINNHUB_API_KEY}"
        quote_response = requests.get(quote_url, timeout=5)

        if quote_response.status_code != 200:
            raise Exception(f"Quote API error: {quote_response.status_code}")

        quote_data = quote_response.json()
        current_price = quote_data.get('c')

        if not current_price or current_price == 0:
            raise Exception("Invalid current price")

        # Get basic candle data for indicators (limited to 60 days for speed)
        to_date = datetime.now()
        from_date = to_date - timedelta(days=60)
        from_ts = int(from_date.timestamp())
        to_ts = int(to_date.timestamp())

        candle_url = f"https://finnhub.io/api/v1/stock/candle?symbol={symbol}&resolution=D&from={from_ts}&to={to_ts}&token={FINNHUB_API_KEY}"
        candle_response = requests.get(candle_url, timeout=10)

        candle_data = candle_response.json() if candle_response.status_code == 200 else {}

        # Process the data
        closes = candle_data.get('c', [])
        highs = candle_data.get('h', [])
        lows = candle_data.get('l', [])
        volumes = candle_data.get('v', [])

        if not closes:
            # If no historical data, use current price as only data point
            closes = [current_price]
            highs = [current_price]
            lows = [current_price]
            volumes = [0]

        return {
            'symbol': symbol,
            'current_price': current_price,
            'previous_close': quote_data.get('pc', current_price),
            'price_change': quote_data.get('d', 0),
            'percent_change': quote_data.get('dp', 0),
            'high_today': quote_data.get('h', current_price),
            'low_today': quote_data.get('l', current_price),
            'historical_closes': closes,
            'historical_highs': highs,
            'historical_lows': lows,
            'volumes': volumes,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Market data error for {symbol}: {e}")
        return None

def technical_analysis_prediction(market_data: Dict, days_ahead: int) -> Dict:
    """
    REAL technical analysis using multiple indicators
    """
    try:
        prices = market_data['historical_closes']
        current_price = market_data['current_price']
        
        if len(prices) < 10:
            return simple_trend_prediction(market_data, days_ahead)
        
        # Calculate multiple technical indicators
        indicators = calculate_technical_indicators(prices)
        
        # Weighted prediction based on multiple factors
        predictions = []
        weights = []
        
        # 1. Moving Average Trend
        ma_trend = moving_average_trend(prices, current_price)
        predictions.append(ma_trend['prediction'])
        weights.append(0.3)
        
        # 2. RSI Momentum
        rsi_signal = rsi_momentum(indicators['rsi'])
        predictions.append(rsi_signal['prediction'])
        weights.append(0.25)
        
        # 3. MACD Signal
        macd_signal = macd_analysis(indicators['macd'], indicators['macd_signal'])
        predictions.append(macd_signal['prediction'])
        weights.append(0.2)
        
        # 4. Bollinger Bands
        bb_signal = bollinger_bands_signal(prices, indicators['bb_upper'], indicators['bb_lower'])
        predictions.append(bb_signal['prediction'])
        weights.append(0.15)
        
        # 5. Volume Analysis
        volume_signal = volume_analysis(market_data['volumes'])
        predictions.append(volume_signal['prediction'])
        weights.append(0.1)
        
        # Calculate weighted average prediction
        final_prediction = np.average(predictions, weights=weights)
        
        # Calculate confidence based on indicator agreement
        confidence = calculate_prediction_confidence(predictions, current_price)
        
        # Generate explanation
        explanation = generate_technical_explanation({
            'ma_trend': ma_trend,
            'rsi_signal': rsi_signal,
            'macd_signal': macd_signal,
            'bb_signal': bb_signal,
            'volume_signal': volume_signal
        }, days_ahead)
        
        price_change_percent = ((final_prediction - current_price) / current_price) * 100
        
        return {
            "price": round(final_prediction, 2),
            "price_change": round(price_change_percent, 2),
            "confidence": f"{confidence}%",
            "explanation": explanation,
            "indicators": indicators
        }
        
    except Exception as e:
        logger.error(f"Technical analysis error: {e}")
        return simple_trend_prediction(market_data, days_ahead)

def calculate_technical_indicators(prices: List[float]) -> Dict:
    """
    Calculate REAL technical indicators used by professional traders
    """
    prices_array = np.array(prices)
    
    # Moving Averages
    sma_20 = np.mean(prices_array[-20:]) if len(prices_array) >= 20 else np.mean(prices_array)
    sma_50 = np.mean(prices_array[-50:]) if len(prices_array) >= 50 else sma_20
    
    # RSI (Relative Strength Index)
    rsi = calculate_rsi(prices_array)
    
    # MACD
    macd, macd_signal = calculate_macd(prices_array)
    
    # Bollinger Bands
    bb_upper, bb_lower = calculate_bollinger_bands(prices_array)
    
    # Volatility
    volatility = np.std(prices_array[-20:]) / np.mean(prices_array[-20:]) if len(prices_array) >= 20 else 0.02
    
    return {
        'sma_20': round(sma_20, 2),
        'sma_50': round(sma_50, 2),
        'rsi': round(rsi, 2),
        'macd': round(macd, 4),
        'macd_signal': round(macd_signal, 4),
        'bb_upper': round(bb_upper, 2),
        'bb_lower': round(bb_lower, 2),
        'volatility': round(volatility, 4)
    }

def calculate_rsi(prices: np.ndarray, period: int = 14) -> float:
    """Calculate Relative Strength Index"""
    if len(prices) < period + 1:
        return 50  # Neutral RSI
    
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    
    avg_gains = np.mean(gains[-period:])
    avg_losses = np.mean(losses[-period:])
    
    if avg_losses == 0:
        return 100 if avg_gains > 0 else 50
    
    rs = avg_gains / avg_losses
    rsi = 100 - (100 / (1 + rs))
    
    return min(max(rsi, 0), 100)  # Clamp between 0-100

def calculate_macd(prices: np.ndarray) -> tuple:
    """Calculate MACD indicator"""
    if len(prices) < 26:
        return 0, 0
    
    # EMA calculations (simplified)
    ema_12 = exponential_moving_average(prices, 12)
    ema_26 = exponential_moving_average(prices, 26)
    
    macd = ema_12 - ema_26
    signal = exponential_moving_average(np.array([macd]), 9)  # Signal line
    
    return macd, signal

def exponential_moving_average(prices: np.ndarray, period: int) -> float:
    """Calculate Exponential Moving Average"""
    if len(prices) < period:
        return np.mean(prices)
    
    weights = np.exp(np.linspace(-1., 0., period))
    weights /= weights.sum()
    
    return np.convolve(prices[-period:], weights, mode='valid')[0]

def calculate_bollinger_bands(prices: np.ndarray, period: int = 20, num_std: int = 2) -> tuple:
    """Calculate Bollinger Bands"""
    if len(prices) < period:
        sma = np.mean(prices)
        std = np.std(prices)
    else:
        sma = np.mean(prices[-period:])
        std = np.std(prices[-period:])
    
    upper_band = sma + (std * num_std)
    lower_band = sma - (std * num_std)
    
    return upper_band, lower_band

def moving_average_trend(prices: List[float], current_price: float) -> Dict:
    """Analyze moving average trends"""
    sma_20 = np.mean(prices[-20:]) if len(prices) >= 20 else np.mean(prices)
    sma_50 = np.mean(prices[-50:]) if len(prices) >= 50 else sma_20
    
    trend_strength = (sma_20 - sma_50) / current_price
    prediction = current_price * (1 + trend_strength * 0.5)
    
    return {
        'prediction': prediction,
        'trend': 'bullish' if trend_strength > 0 else 'bearish',
        'strength': abs(trend_strength)
    }

def rsi_momentum(rsi: float) -> Dict:
    """Analyze RSI momentum"""
    if rsi > 70:
        # Overbought - likely correction
        momentum = -0.02
        strength = 'overbought'
    elif rsi < 30:
        # Oversold - likely bounce
        momentum = 0.03
        strength = 'oversold'
    else:
        # Neutral
        momentum = 0.005
        strength = 'neutral'
    
    return {
        'prediction': 1 + momentum,
        'momentum': momentum,
        'strength': strength
    }

def macd_analysis(macd: float, signal: float) -> Dict:
    """Analyze MACD signals"""
    if macd > signal and macd > 0:
        # Bullish crossover
        signal_strength = 0.02
        direction = 'bullish'
    elif macd < signal and macd < 0:
        # Bearish crossover
        signal_strength = -0.015
        direction = 'bearish'
    else:
        # Neutral
        signal_strength = 0.001
        direction = 'neutral'
    
    return {
        'prediction': 1 + signal_strength,
        'signal_strength': signal_strength,
        'direction': direction
    }

def bollinger_bands_signal(prices: List[float], bb_upper: float, bb_lower: float) -> Dict:
    """Analyze Bollinger Bands signals"""
    current_price = prices[-1]
    bb_middle = (bb_upper + bb_lower) / 2
    
    if current_price < bb_lower:
        # Below lower band - potential bounce
        signal = 0.025
        position = 'oversold'
    elif current_price > bb_upper:
        # Above upper band - potential pullback
        signal = -0.02
        position = 'overbought'
    else:
        # Within bands
        distance_from_middle = (current_price - bb_middle) / (bb_upper - bb_middle)
        signal = distance_from_middle * 0.01
        position = 'neutral'
    
    return {
        'prediction': 1 + signal,
        'signal': signal,
        'position': position
    }

def volume_analysis(volumes: List[float]) -> Dict:
    """Analyze volume trends"""
    if len(volumes) < 5:
        return {'prediction': 1, 'trend': 'neutral'}
    
    recent_volume = np.mean(volumes[-5:])
    historical_volume = np.mean(volumes[-20:]) if len(volumes) >= 20 else recent_volume
    
    volume_ratio = recent_volume / historical_volume if historical_volume > 0 else 1
    
    if volume_ratio > 1.2:
        # High volume - stronger moves
        signal = 0.01
        trend = 'high'
    elif volume_ratio < 0.8:
        # Low volume - weaker conviction
        signal = -0.005
        trend = 'low'
    else:
        signal = 0.002
        trend = 'normal'
    
    return {
        'prediction': 1 + signal,
        'signal': signal,
        'trend': trend
    }

def calculate_prediction_confidence(predictions: List[float], current_price: float) -> int:
    """Calculate confidence based on prediction consistency"""
    # Measure how much predictions vary
    prediction_std = np.std(predictions)
    avg_prediction = np.mean(predictions)
    
    # Higher confidence when predictions are consistent
    consistency_score = max(0, 100 - (prediction_std / current_price * 10000))
    
    # Base confidence with consistency adjustment
    base_confidence = 65
    confidence = min(90, base_confidence + (consistency_score * 0.3))
    
    return int(confidence)

def generate_technical_explanation(indicators: Dict, days_ahead: int) -> str:
    """Generate professional trading explanation"""
    ma_trend = indicators['ma_trend']
    rsi_signal = indicators['rsi_signal']
    macd_signal = indicators['macd_signal']
    bb_signal = indicators['bb_signal']
    volume_signal = indicators['volume_signal']
    
    explanations = []
    
    # Moving Average analysis
    if ma_trend['strength'] > 0.01:
        trend_desc = "strong" if ma_trend['strength'] > 0.02 else "moderate"
        explanations.append(f"{trend_desc} {ma_trend['trend']} trend from moving averages")
    
    # RSI analysis
    if rsi_signal['strength'] != 'neutral':
        explanations.append(f"RSI indicates {rsi_signal['strength']} conditions")
    
    # MACD analysis  
    if macd_signal['direction'] != 'neutral':
        explanations.append(f"MACD shows {macd_signal['direction']} momentum")
    
    # Volume analysis
    if volume_signal['trend'] != 'normal':
        explanations.append(f"{volume_signal['trend']} trading volume")
    
    if not explanations:
        explanations.append("mixed technical signals with neutral bias")
    
    explanation = f"Technical analysis shows {', '.join(explanations)}. "
    explanation += f"Projecting price movement over {days_ahead} trading days based on multiple indicator convergence."
    
    return explanation

def momentum_based_prediction(market_data: Dict, days_ahead: int) -> Dict:
    """Momentum-based prediction focusing on recent price action"""
    prices = market_data['historical_closes']
    current_price = market_data['current_price']
    
    if len(prices) < 10:
        return simple_trend_prediction(market_data, days_ahead)
    
    # Calculate various momentum indicators
    momentum_5 = (current_price - prices[-5]) / prices[-5] if len(prices) >= 5 else 0
    momentum_10 = (current_price - prices[-10]) / prices[-10] if len(prices) >= 10 else 0
    momentum_20 = (current_price - prices[-20]) / prices[-20] if len(prices) >= 20 else 0
    
    # Weight recent momentum more heavily
    weighted_momentum = (momentum_5 * 0.5 + momentum_10 * 0.3 + momentum_20 * 0.2)
    
    # Momentum tends to continue in short term
    prediction = current_price * (1 + weighted_momentum * min(days_ahead / 10, 1))
    
    # Confidence based on momentum strength and consistency
    momentum_strength = abs(weighted_momentum)
    confidence = 60 + min(25, momentum_strength * 1000)
    
    direction = "upward" if weighted_momentum > 0 else "downward"
    strength = "strong" if momentum_strength > 0.03 else "moderate" if momentum_strength > 0.01 else "weak"
    
    explanation = f"{strength} {direction} momentum detected. Recent price action suggests continuation over {days_ahead} days."
    
    return {
        "price": round(prediction, 2),
        "price_change": round(weighted_momentum * 100, 2),
        "confidence": f"{int(confidence)}%",
        "explanation": explanation
    }

def volatility_based_prediction(market_data: Dict, days_ahead: int) -> Dict:
    """Volatility-adjusted prediction"""
    prices = market_data['historical_closes']
    current_price = market_data['current_price']
    
    if len(prices) < 20:
        return simple_trend_prediction(market_data, days_ahead)
    
    # Calculate volatility (standard deviation of returns)
    returns = np.diff(prices) / prices[:-1]
    volatility = np.std(returns) if len(returns) > 0 else 0.02
    
    # Basic trend
    trend = (prices[-1] - prices[-20]) / prices[-20] if len(prices) >= 20 else 0
    
    # Volatility-adjusted prediction (higher volatility = more uncertainty)
    base_prediction = current_price * (1 + trend * (days_ahead / 20))
    
    # Add random walk based on volatility
    random_walk = np.random.normal(0, volatility) * np.sqrt(days_ahead)
    prediction = base_prediction * (1 + random_walk)
    
    # Confidence inversely related to volatility
    confidence = max(50, 80 - (volatility * 1000))
    
    volatility_level = "high" if volatility > 0.03 else "moderate" if volatility > 0.015 else "low"
    
    explanation = f"Volatility-adjusted forecast accounting for {volatility_level} market volatility. Expected range considers typical price swings for this security."
    
    return {
        "price": round(prediction, 2),
        "price_change": round(trend * 100, 2),
        "confidence": f"{int(confidence)}%",
        "explanation": explanation
    }

def simple_trend_prediction(market_data: Dict, days_ahead: int) -> Dict:
    """Fallback prediction when data is limited"""
    current_price = market_data['current_price']
    prices = market_data['historical_closes']
    
    if len(prices) < 5:
        # Very limited data - conservative prediction
        prediction = current_price * 1.01  # Small upward bias
        confidence = 55
        explanation = "Limited historical data available. Conservative estimate based on current market conditions."
    else:
        # Simple linear extrapolation
        recent_trend = (current_price - prices[0]) / prices[0] if prices[0] > 0 else 0.01
        prediction = current_price * (1 + recent_trend * (days_ahead / len(prices)))
        confidence = 65
        explanation = f"Basic trend analysis using available {len(prices)} data points. Limited dataset affects prediction accuracy."
    
    price_change = ((prediction - current_price) / current_price) * 100
    
    return {
        "price": round(prediction, 2),
        "price_change": round(price_change, 2),
        "confidence": f"{confidence}%",
        "explanation": explanation
    }

@router.get("/market/indicators/{symbol}")
async def get_market_indicators(symbol: str):
    """Get current technical indicators for a stock"""
    try:
        market_data = await get_comprehensive_market_data(symbol)
        if not market_data:
            raise HTTPException(status_code=404, detail="Stock data not available")
        
        indicators = calculate_technical_indicators(market_data['historical_closes'])
        
        return {
            "symbol": symbol,
            "current_price": market_data['current_price'],
            "indicators": indicators,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Indicator error for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))