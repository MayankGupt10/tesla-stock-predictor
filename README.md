# ⚡ Tesla Stock Price Predictor

A full Deep Learning project for Tesla stock price prediction using **SimpleRNN** and **LSTM** networks, built with Streamlit.

---

## 🚀 Features

- **EDA**: Candlestick charts, moving averages, volume analysis, correlation heatmap, daily returns distribution
- **Data Preprocessing**: Missing value handling, MinMax scaling, sequence creation with configurable lookback window
- **Model Training**: SimpleRNN and LSTM with real-time training progress, loss curve visualization
- **Multi-Day Forecast**: 1-day, 5-day, and 10-day ahead predictions
- **Grid Search**: Hyperparameter tuning across units, dropout, and learning rate
- **Residual Analysis**: Model error visualization

---

## 📁 Project Structure

```
tesla_project/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── TSLA.csv            # Tesla stock dataset
└── README.md           # This file
```

---

## ⚙️ Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit app

```bash
streamlit run app.py
```

### 3. Open in browser

The app will open at `http://localhost:8501`

---

## 🌐 Deploy on Streamlit Cloud

1. Push this project to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app.py` as the main file
5. Click **Deploy**

---

## 📊 Model Architecture

### SimpleRNN
```
SimpleRNN(units, return_sequences=True)
Dropout(rate)
SimpleRNN(units)
Dropout(rate)
Dense(1)
```

### LSTM
```
LSTM(units, return_sequences=True)
Dropout(rate)
LSTM(units)
Dropout(rate)
Dense(1)
```

Both models use:
- **Loss**: Mean Squared Error (MSE)
- **Optimizer**: Adam
- **Early Stopping**: patience=10

---

## 📈 Dataset

- **Source**: TSLA.csv (Tesla stock prices from 2010)
- **Target Variable**: Adj Close (Adjusted Closing Price)
- **Features**: Date, Open, High, Low, Close, Adj Close, Volume

---

## 🎯 Evaluation Metrics

- MSE — Mean Squared Error
- RMSE — Root Mean Squared Error  
- MAE — Mean Absolute Error
- R² — Coefficient of Determination

---

## 🔬 Hyperparameter Tuning

Grid Search over:
- **Units**: [32, 64, 128]
- **Dropout**: [0.1, 0.2, 0.3]
- **Learning Rate**: [0.001, 0.0005]

---

## 📝 Key Insights

1. **LSTM vs SimpleRNN**: LSTM typically achieves lower RMSE due to gating mechanisms that handle long-range dependencies
2. **Missing Values**: Forward-fill preserves temporal continuity without introducing future data leakage
3. **Scaling**: MinMaxScaler improves gradient flow and model convergence
4. **Window Size**: Larger windows capture more context but increase training time

---

*Built with ❤️ using Streamlit, TensorFlow, and Plotly*
