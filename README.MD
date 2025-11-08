# 📈 Stock Predictor - AI-Powered Stock Price Prediction

![Stock Predictor](https://img.shields.io/badge/Stock-Predictor-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-green)
![React](https://img.shields.io/badge/Frontend-React-purple)
![Machine Learning](https://img.shields.io/badge/ML-Predictions-orange)

A full-stack web application that provides intelligent stock price predictions using multiple machine learning models with real-time data integration.

## 🚀 Live Demo

**Frontend**: http://localhost:3000
**Backend API**: http://localhost:8000
**API Documentation**: http://localhost:8000/docs

## Features

### Smart Stock Search
- Real-time stock symbol search using Finnhub API
- Intelligent filtering for common stocks
- Fast, responsive search results

### Multiple Prediction Models
- **Linear Regression**: Statistical trend analysis
- **Moving Average**: Technical indicator-based predictions
- **Momentum Analysis**: Price movement pattern recognition
- **LSTM Neural Network**: Deep learning time series forecasting

### Interactive Visualization
- Beautiful, responsive price prediction charts
- Historical data + future projections
- Interactive hover tooltips and legends
- Professional dark theme with yellow accents

### High Performance
- Fast response times (< 3 seconds)
- Smart caching system
- Graceful fallback mechanisms
- Real-time data integration

## System Architecture

```
Frontend (React) ←→ Backend (FastAPI) ←→ External APIs (Finnhub)
     ↑                    ↑
   User                Prediction
  Interface            Algorithms
```

### Technology Stack

**Frontend:**
- React 18 + JavaScript
- Chart.js for data visualization
- Axios for API communication
- CSS3 with modern responsive design

**Backend:**
- FastAPI (Python)
- NumPy for mathematical computations
- Requests for external API calls
- Uvicorn ASGI server

**External Services:**
- Finnhub API for real stock data
- CORS-enabled for secure cross-origin requests

## 📁 Project Structure

```
stock-predictor/
├── frontend/                 # React application
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   │   ├── SearchBar.js
│   │   │   ├── Predictor.js
│   │   │   ├── StockData.js
│   │   │   └── PriceChart.js
│   │   ├── App.js
│   │   ├── App.css
│   │   └── index.js
│   └── package.json
├── backend/                  # FastAPI application
│   ├── api/
│   │   └── routes.py        # API route handlers
│   ├── main.py              # FastAPI app initialization
│   ├── requirements.txt     # Python dependencies
│   └── .env                 # Environment variables
└── README.md
```

## 🛠️ Installation & Setup

### Prerequisites
- Node.js 16+ and npm
- Python 3.9+
- Finnhub API key (free tier available)

### 1. Backend Setup

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
echo "FINNHUB_API_KEY=your_finnhub_api_key_here" > .env

# Start the backend server
python main.py
```

The backend will start on `http://127.0.0.1:8000`

### 2. Frontend Setup

```bash
# Open new terminal and navigate to frontend
cd frontend

# Install dependencies
npm install

# Start the development server
npm start
```

The frontend will start on `http://localhost:3000`

## 🎯 How to Use

### 1. Search for Stocks
- Enter a stock symbol or company name in the search bar
- Browse through filtered results
- Select a stock to analyze

### 2. Configure Prediction
- Choose prediction model:
  - **Linear Regression**: Best for trend analysis
  - **Moving Average**: Ideal for technical analysis
  - **Momentum**: Good for volatile stocks
- Set prediction horizon (1-90 days)
- Click "Predict Price"

### 3. Analyze Results
- View predicted price with confidence score
- Read detailed explanation of the prediction
- Explore interactive price chart
- Compare different models

## 🔧 API Endpoints

### Backend Routes

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `GET` | `/health` | Service status |
| `GET` | `/api/v1/search/{query}` | Search stocks |
| `POST` | `/api/v1/predict` | Generate price prediction |
| `GET` | `/docs` | Interactive API documentation |

### Example API Usage

```python
# Search for stocks
GET http://localhost:8000/api/v1/search/AAPL

# Get price prediction
POST http://localhost:8000/api/v1/predict
{
    "symbol": "AAPL",
    "model_type": "lr",
    "days": 30
}
```

## 🤖 Prediction Algorithms

### Linear Regression
- Uses statistical analysis of price trends
- Considers historical price patterns
- Provides trend-based projections
- **Best for**: Stable, trending stocks

### Moving Average
- Analyzes technical indicators
- Uses crossover strategies
- Momentum-based predictions
- **Best for**: Technical analysis enthusiasts

### Momentum Analysis
- Detects price movement patterns
- Volatility-adjusted predictions
- Short-term trend projections
- **Best for**: High-volatility stocks

### LSTM Neural Network
- Deep learning time series analysis
- Pattern recognition in historical data
- Complex market behavior modeling
- **Best for**: Advanced pattern analysis

## 🎨 UI/UX Features

### Design System
- **Color Scheme**: Professional dark theme with yellow accents
- **Typography**: Clean, readable fonts with proper hierarchy
- **Layout**: Full-screen responsive design
- **Interactions**: Smooth hover effects and transitions

### Responsive Design
- **Desktop**: Optimized for large screens
- **Tablet**: Adaptive grid layouts
- **Mobile**: Touch-friendly interface

### Data Visualization
- Interactive Chart.js graphs
- Real-time price updates
- Historical vs prediction differentiation
- Professional tooltips and legends

## 🔒 Environment Variables

### Backend (.env)
```env
FINNHUB_API_KEY=your_finnhub_api_key_here
```

### Getting Finnhub API Key
1. Visit [Finnhub.io](https://finnhub.io)
2. Create free account
3. Get API key from dashboard
4. Add to backend/.env file

## 🚀 Performance Optimizations

### Backend
- FastAPI async endpoints
- Request timeouts and retries
- Smart caching system
- Efficient algorithm implementations

### Frontend
- Component-level state management
- Efficient re-rendering
- Optimized API calls
- Responsive image loading

## 🧪 Testing

### Backend Testing
```bash
cd backend
pytest tests/ -v
```

### Frontend Testing
```bash
cd frontend
npm test
```

### API Testing
```bash
# Test search endpoint
curl http://localhost:8000/api/v1/search/AAPL

# Test prediction endpoint
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"symbol":"AAPL","model_type":"lr","days":30}'
```

## 📊 Sample Predictions

| Stock | Model | Predicted Price | Confidence |
|-------|-------|-----------------|------------|
| AAPL | Linear Regression | $182.45 | 85.2% |
| TSLA | Momentum | $248.70 | 78.5% |
| GOOGL | Moving Average | $138.20 | 82.1% |
| MSFT | LSTM | $375.80 | 79.8% |

## 🔮 Future Enhancements

### Planned Features
- [ ] User accounts and portfolio tracking
- [ ] Real-time price alerts
- [ ] Advanced technical indicators
- [ ] Social sentiment analysis
- [ ] Portfolio optimization suggestions
- [ ] Mobile app version

### Technical Improvements
- [ ] Database integration for historical data
- [ ] Machine learning model training pipeline
- [ ] Real-time WebSocket updates
- [ ] Advanced caching strategies
- [ ] Microservices architecture

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details.

## 🐛 Troubleshooting

### Common Issues

**Backend won't start:**
- Check Python version (requires 3.9+)
- Verify virtual environment is activated
- Ensure all dependencies are installed
- Check FINNHUB_API_KEY in .env file

**Frontend connection issues:**
- Verify backend is running on port 8000
- Check CORS configuration
- Ensure no firewall blocking requests

**API rate limiting:**
- Finnhub free tier has rate limits
- Implement caching for frequent requests
- Consider upgrading API plan for heavy usage

### Getting Help
- Check [Issues](../../issues) for known problems
- Create new issue with detailed description
- Include error logs and system information

## 🙏 Acknowledgments

- [Finnhub](https://finnhub.io) for providing stock market data API
- [FastAPI](https://fastapi.tiangolo.com) for the excellent web framework
- [React](https://reactjs.org) for the frontend framework
- [Chart.js](https://chartjs.org) for beautiful data visualizations

---

**Built with ❤️ for the trading and investment community**

*Disclaimer: This tool is for educational and research purposes only. Stock predictions are not financial advice. Always conduct your own research and consult with qualified financial advisors before making investment decisions.*