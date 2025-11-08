import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from typing import List
import pandas as pd
from scipy import stats

class BaseModel:
    def train(self, data: List[float]):
        raise NotImplementedError
        
    def predict(self, days_ahead: int) -> float:
        raise NotImplementedError
        
    def get_confidence(self) -> float:
        raise NotImplementedError
        
    def get_explanation(self) -> str:
        raise NotImplementedError

def calculate_technical_indicators(prices):
    df = pd.DataFrame(prices, columns=['price'])
    
    # Calculate RSI
    delta = df['price'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Calculate MACD
    exp1 = df['price'].ewm(span=12, adjust=False).mean()
    exp2 = df['price'].ewm(span=26, adjust=False).mean()
    df['macd'] = exp1 - exp2
    
    # Calculate Bollinger Bands
    df['sma'] = df['price'].rolling(window=20).mean()
    df['std'] = df['price'].rolling(window=20).std()
    df['upper_band'] = df['sma'] + (df['std'] * 2)
    df['lower_band'] = df['sma'] - (df['std'] * 2)
    
    return df

class LinearRegressionModel(BaseModel):
    def __init__(self):
        self.model = LinearRegression()
        self.last_price = None
        self.confidence = 0
        self.trend_strength = 0
        self.scaler = StandardScaler()
        self.data = None        # ✅ store training data
        self.days_ahead = 1     # ✅ default value for confidence adjustment

    def train(self, data: List[float]):
        if len(data) < 30:
            raise ValueError("Insufficient data for training")
            
        self.data = data        # ✅ store the dataset
        self.last_price = data[-1]
        df = calculate_technical_indicators(data)
        
        # Create features
        df['momentum'] = df['price'].diff(5)
        df['volatility'] = df['price'].rolling(window=20).std()
        df['trend'] = df['price'].rolling(window=20).mean()
        
        # Remove NaN values
        df = df.dropna()
        
        # Prepare features for training
        features = df[['price', 'rsi', 'macd', 'momentum', 'volatility', 'trend']].values
        features = self.scaler.fit_transform(features)
        
        # Target values are the next day's price
        X = features[:-1]
        y = df['price'].values[1:]
        
        # Train the model
        self.model.fit(X, y)
        
        # Calculate confidence based on R² score
        self.confidence = self.model.score(X, y)
        
        # Calculate trend strength (slope of last 30 days)
        self.trend_strength = abs(stats.linregress(range(len(data[-30:])), data[-30:])[0])

    def predict(self, days_ahead: int) -> float:
        if days_ahead <= 0:
            raise ValueError("Days ahead must be positive")

        self.days_ahead = days_ahead  # ✅ store for confidence adjustment

        # Get the most recent feature set
        df = calculate_technical_indicators(self.data)
        df['momentum'] = df['price'].diff(5)
        df['volatility'] = df['price'].rolling(window=20).std()
        df['trend'] = df['price'].rolling(window=20).mean()
        df = df.dropna()

        last_features = df[['price', 'rsi', 'macd', 'momentum', 'volatility', 'trend']].values[-1:]
        last_features = self.scaler.transform(last_features)
        
        # Make iterative predictions
        predicted_price = self.last_price
        for _ in range(days_ahead):
            predicted_price = float(self.model.predict(last_features)[0])
            last_features[0][0] = predicted_price  # update price for next iteration
            
        return predicted_price
        
    def get_confidence(self) -> float:
        # Adjust confidence based on trend strength and prediction horizon
        adjusted_confidence = self.confidence * (1 - 0.1 * np.log(1 + self.days_ahead))
        return max(0, min(1, adjusted_confidence))
        
    def get_explanation(self) -> str:
        trend = "strong upward" if self.model.coef_[0] > 0.1 else \
                "moderate upward" if self.model.coef_[0] > 0 else \
                "moderate downward" if self.model.coef_[0] > -0.1 else \
                "strong downward"
        
        confidence_level = "high" if self.confidence > 0.7 else \
                           "moderate" if self.confidence > 0.4 else "low"
                         
        return (
            f"Analysis shows a {trend} trend with {confidence_level} confidence "
            f"({round(self.confidence * 100, 1)}%). "
            "Based on technical indicators including RSI, MACD, and Bollinger Bands."
        )

class MovingAverageModel(BaseModel):
    def __init__(self):
        self.data = None
        self.last_price = None
        self.ma_short = None
        self.ma_long = None
        self.volatility = None
        self.trend_strength = None
        self.support_level = None
        self.resistance_level = None
        
    def calculate_support_resistance(self, data, window=20):
        """Calculate dynamic support and resistance levels"""
        df = pd.DataFrame(data, columns=['price'])
        df['rolling_min'] = df['price'].rolling(window=window).min()
        df['rolling_max'] = df['price'].rolling(window=window).max()
        
        recent_min = df['rolling_min'].dropna().iloc[-5:].min()
        recent_max = df['rolling_max'].dropna().iloc[-5:].max()
        
        return recent_min, recent_max
        
    def train(self, data: List[float]):
        if len(data) < 90:
            raise ValueError("Insufficient data for training")
            
        self.data = data
        self.last_price = data[-1]
        
        # Calculate multiple moving averages
        self.ma_short = np.mean(data[-20:])  # 20-day MA
        self.ma_medium = np.mean(data[-50:])  # 50-day MA
        self.ma_long = np.mean(data[-100:])  # 100-day MA
        
        # Calculate volatility using exponential weighted standard deviation
        df = pd.DataFrame(data[-30:], columns=['price'])
        self.volatility = df['price'].ewm(span=20).std().iloc[-1] / self.last_price
        
        # Calculate trend strength using linear regression
        x = np.arange(len(data[-30:]))
        slope, _, r_value, _, _ = stats.linregress(x, data[-30:])
        self.trend_strength = abs(r_value) * np.sign(slope)
        
        # Calculate support and resistance levels
        self.support_level, self.resistance_level = self.calculate_support_resistance(data)
        
    def predict(self, days_ahead: int) -> float:
        if days_ahead <= 0:
            raise ValueError("Days ahead must be positive")
            
        # Weight different signals
        ma_signal = (self.ma_short - self.ma_medium) * 0.5 + \
                   (self.ma_medium - self.ma_long) * 0.3
                   
        # Adjust prediction based on support/resistance levels
        price_range = self.resistance_level - self.support_level
        position_in_range = (self.last_price - self.support_level) / price_range
        
        # Base prediction on weighted signals
        base_prediction = self.last_price * (1 + (ma_signal / self.last_price) * \
                         (days_ahead/20) * (1 + self.trend_strength))
        
        # Adjust prediction based on position between support and resistance
        if position_in_range > 0.8:  # Near resistance
            base_prediction *= 0.95  # Reduce prediction
        elif position_in_range < 0.2:  # Near support
            base_prediction *= 1.05  # Increase prediction
            
        return base_prediction
        
    def get_confidence(self) -> float:
        # Calculate confidence based on multiple factors
        trend_confidence = abs(self.trend_strength)
        volatility_factor = max(0, 1 - self.volatility * 5)
        ma_alignment = 1 - abs(self.ma_short - self.ma_medium) / self.ma_short
        
        # Combine factors with weights
        confidence = (trend_confidence * 0.4 + 
                     volatility_factor * 0.3 + 
                     ma_alignment * 0.3)
                     
        return max(0, min(1, confidence))
        
    def get_explanation(self) -> str:
        # Determine trend direction and strength
        trend_type = "strongly bullish" if self.trend_strength > 0.7 else \
                    "moderately bullish" if self.trend_strength > 0.3 else \
                    "neutral" if abs(self.trend_strength) <= 0.3 else \
                    "moderately bearish" if self.trend_strength > -0.7 else \
                    "strongly bearish"
        
        # Analyze moving average alignment
        ma_analysis = "upward" if self.ma_short > self.ma_medium > self.ma_long else \
                     "downward" if self.ma_short < self.ma_medium < self.ma_long else \
                     "mixed"
        
        # Analyze price position
        price_position = "near resistance" if self.last_price > (self.resistance_level * 0.95) else \
                        "near support" if self.last_price < (self.support_level * 1.05) else \
                        "mid-range"
        
        return f"Market shows a {trend_type} trend with {ma_analysis} moving averages. " + \
               f"Price is {price_position} with {round(self.get_confidence() * 100, 1)}% confidence. " + \
               f"Volatility is {'high' if self.volatility > 0.02 else 'moderate' if self.volatility > 0.01 else 'low'}."