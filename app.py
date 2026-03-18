import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import itertools
import os

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tesla Stock Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0a0a0f 0%, #0d1117 50%, #0a0f0a 100%);
}

h1, h2, h3 {
    font-family: 'Orbitron', monospace !important;
    color: #e31937 !important;
    letter-spacing: 2px;
}

.metric-card {
    background: linear-gradient(135deg, #111827, #1f2937);
    border: 1px solid #e31937;
    border-radius: 8px;
    padding: 16px;
    text-align: center;
    box-shadow: 0 0 20px rgba(227,25,55,0.2);
}

.metric-val {
    font-family: 'Orbitron', monospace;
    font-size: 1.6rem;
    color: #e31937;
    font-weight: 900;
}

.metric-label {
    color: #9ca3af;
    font-size: 0.85rem;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.section-header {
    background: linear-gradient(90deg, #e31937 0%, transparent 100%);
    padding: 8px 16px;
    border-radius: 4px;
    margin: 20px 0 12px 0;
}

.stSidebar {
    background: #0d1117 !important;
}

.stButton>button {
    background: linear-gradient(135deg, #e31937, #c41230);
    color: white;
    font-family: 'Orbitron', monospace;
    letter-spacing: 1px;
    border: none;
    border-radius: 4px;
    padding: 10px 24px;
    font-weight: 700;
}

.stButton>button:hover {
    background: linear-gradient(135deg, #ff2244, #e31937);
    transform: translateY(-1px);
    box-shadow: 0 4px 15px rgba(227,25,55,0.4);
}

.stSelectbox, .stSlider {
    color: white;
}

[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #1f2937;
    border-radius: 8px;
    padding: 12px;
}

[data-testid="stMetricValue"] {
    color: #e31937 !important;
    font-family: 'Orbitron', monospace;
}

.info-box {
    background: rgba(227,25,55,0.08);
    border-left: 3px solid #e31937;
    padding: 12px 16px;
    border-radius: 0 6px 6px 0;
    margin: 8px 0;
    color: #d1d5db;
}
</style>
""", unsafe_allow_html=True)

# ─── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 30px 0 10px 0;'>
    <h1 style='font-size:2.8rem; margin-bottom:0;'>⚡ TESLA STOCK PREDICTOR</h1>
    <p style='color:#9ca3af; font-family:Rajdhani; font-size:1.1rem; letter-spacing:3px;'>
        DEEP LEARNING · SimpleRNN vs LSTM · TIME SERIES FORECASTING
    </p>
</div>
""", unsafe_allow_html=True)
st.divider()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<h2>⚙️ CONFIG</h2>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload TSLA.csv", type=["csv"])
    st.markdown("---")
    st.markdown("**Model Settings**")
    window_size = st.slider("Lookback Window (days)", 30, 120, 60, 10)
    epochs = st.slider("Epochs", 10, 100, 50, 10)
    batch_size = st.selectbox("Batch Size", [16, 32, 64], index=1)
    units = st.selectbox("RNN/LSTM Units", [32, 64, 128], index=1)
    dropout = st.slider("Dropout Rate", 0.0, 0.5, 0.2, 0.05)
    lr = st.selectbox("Learning Rate", [0.001, 0.0005, 0.0001], index=0)
    test_split = st.slider("Test Split (%)", 10, 30, 20, 5)
    st.markdown("---")
    st.markdown("**Prediction Horizons**")
    horizons = st.multiselect("Predict N days ahead", [1, 5, 10], default=[1, 5, 10])
    st.markdown("---")
    run_btn = st.button("🚀 TRAIN MODELS", use_container_width=True)
    st.markdown("---")
    st.markdown("**GridSearchCV**")
    run_grid = st.button("🔍 RUN GRID SEARCH", use_container_width=True)

# ─── Load Data ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data(source):
    if source is not None:
        df = pd.read_csv(source, parse_dates=["Date"])
    else:
        df = pd.read_csv("TSLA.csv", parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

df = load_data(uploaded)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 EDA", "🔬 Data Prep", "🤖 Model Training", "📈 Results & Forecast", "🔍 Grid Search"
])

# ══════════════════════════════════════════════════════════
# TAB 1 — EDA
# ══════════════════════════════════════════════════════════
with tab1:
    st.markdown("<h2>Exploratory Data Analysis</h2>", unsafe_allow_html=True)

    # Basic stats
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Date Range", f"{df['Date'].dt.year.min()} – {df['Date'].dt.year.max()}")
    col3.metric("Max Close", f"${df['Close'].max():,.2f}")
    col4.metric("Min Close", f"${df['Close'].min():,.2f}")

    st.markdown("### Raw Data Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("### Descriptive Statistics")
    st.dataframe(df.describe().round(2), use_container_width=True)

    # Missing values
    st.markdown("### Missing Values")
    miss = df.isnull().sum().reset_index()
    miss.columns = ["Column", "Missing Count"]
    miss["Missing %"] = (miss["Missing Count"] / len(df) * 100).round(2)
    st.dataframe(miss, use_container_width=True)
    if miss["Missing Count"].sum() == 0:
        st.markdown('<div class="info-box">✅ No missing values found in the dataset.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="info-box">⚠️ Missing values detected — handled via forward-fill for time-series continuity.</div>', unsafe_allow_html=True)

    # Price chart
    st.markdown("### Closing Price History")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"],
        mode="lines", name="Close",
        line=dict(color="#e31937", width=1.5),
        fill="tozeroy", fillcolor="rgba(227,25,55,0.07)"
    ))
    fig.update_layout(
        template="plotly_dark", height=400,
        xaxis_title="Date", yaxis_title="Close Price (USD)",
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        font=dict(family="Rajdhani")
    )
    st.plotly_chart(fig, use_container_width=True)

    # OHLC Candlestick (last 180 days)
    st.markdown("### OHLC Candlestick (Last 180 Trading Days)")
    df_recent = df.tail(180)
    fig2 = go.Figure(go.Candlestick(
        x=df_recent["Date"],
        open=df_recent["Open"], high=df_recent["High"],
        low=df_recent["Low"], close=df_recent["Close"],
        increasing_line_color="#00ff88", decreasing_line_color="#e31937"
    ))
    fig2.update_layout(
        template="plotly_dark", height=400,
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        xaxis_rangeslider_visible=False,
        font=dict(family="Rajdhani")
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Volume
    st.markdown("### Volume Over Time")
    fig3 = go.Figure(go.Bar(
        x=df["Date"], y=df["Volume"],
        marker_color="rgba(227,25,55,0.5)"
    ))
    fig3.update_layout(
        template="plotly_dark", height=300,
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        font=dict(family="Rajdhani")
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Correlation heatmap
    st.markdown("### Feature Correlation Heatmap")
    corr = df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].corr()
    fig4 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                     template="plotly_dark")
    fig4.update_layout(paper_bgcolor="#0d1117", height=400, font=dict(family="Rajdhani"))
    st.plotly_chart(fig4, use_container_width=True)

    # Moving averages
    st.markdown("### Moving Averages (MA20, MA50, MA200)")
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["MA200"] = df["Close"].rolling(200).mean()
    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Close", line=dict(color="#e31937", width=1)))
    fig5.add_trace(go.Scatter(x=df["Date"], y=df["MA20"], name="MA20", line=dict(color="#facc15", width=1.5, dash="dot")))
    fig5.add_trace(go.Scatter(x=df["Date"], y=df["MA50"], name="MA50", line=dict(color="#60a5fa", width=1.5, dash="dash")))
    fig5.add_trace(go.Scatter(x=df["Date"], y=df["MA200"], name="MA200", line=dict(color="#34d399", width=2)))
    fig5.update_layout(template="plotly_dark", height=400,
                       paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                       font=dict(family="Rajdhani"))
    st.plotly_chart(fig5, use_container_width=True)

    # Daily returns distribution
    st.markdown("### Daily Returns Distribution")
    df["Daily_Return"] = df["Close"].pct_change()
    fig6 = px.histogram(df.dropna(), x="Daily_Return", nbins=100,
                        color_discrete_sequence=["#e31937"], template="plotly_dark",
                        labels={"Daily_Return": "Daily Return"})
    fig6.update_layout(paper_bgcolor="#0d1117", height=350, font=dict(family="Rajdhani"))
    st.plotly_chart(fig6, use_container_width=True)

    # Yearly price trend
    st.markdown("### Yearly Average Close Price")
    yearly = df.groupby(df["Date"].dt.year)["Close"].mean().reset_index()
    yearly.columns = ["Year", "Avg Close"]
    fig7 = px.bar(yearly, x="Year", y="Avg Close",
                  color="Avg Close", color_continuous_scale="Reds",
                  template="plotly_dark")
    fig7.update_layout(paper_bgcolor="#0d1117", height=350, font=dict(family="Rajdhani"))
    st.plotly_chart(fig7, use_container_width=True)


# ══════════════════════════════════════════════════════════
# TAB 2 — DATA PREPROCESSING
# ══════════════════════════════════════════════════════════
with tab2:
    st.markdown("<h2>Data Preprocessing</h2>", unsafe_allow_html=True)

    # Handle missing values
    df_clean = df[["Date", "Close", "Adj Close"]].copy()
    df_clean.ffill(inplace=True)
    df_clean.bfill(inplace=True)

    st.markdown('<div class="info-box">🔧 <b>Missing Value Strategy:</b> For time-series data, forward-fill (ffill) is used to propagate last known price forward — preserving temporal continuity and avoiding data leakage from future values.</div>', unsafe_allow_html=True)

    # Feature used
    st.markdown("### Target Feature: Adj Close")
    st.markdown('<div class="info-box">📌 <b>Why Adj Close?</b> Adjusted close accounts for corporate actions (splits, dividends), making it more reliable for modeling long-term price trends.</div>', unsafe_allow_html=True)

    # Scaling
    close_data = df_clean["Adj Close"].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close_data)

    fig_scale = make_subplots(rows=1, cols=2, subplot_titles=["Original Adj Close", "Scaled (MinMax 0–1)"])
    fig_scale.add_trace(go.Scatter(y=close_data.flatten(), line=dict(color="#e31937"), name="Original"), row=1, col=1)
    fig_scale.add_trace(go.Scatter(y=scaled.flatten(), line=dict(color="#60a5fa"), name="Scaled"), row=1, col=2)
    fig_scale.update_layout(template="plotly_dark", height=350,
                             paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                             font=dict(family="Rajdhani"), showlegend=False)
    st.plotly_chart(fig_scale, use_container_width=True)

    # Train/Test split viz
    split_idx = int(len(scaled) * (1 - test_split / 100))
    train_size = split_idx
    test_size = len(scaled) - split_idx

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(scaled))
    col2.metric("Training Samples", train_size)
    col3.metric("Test Samples", test_size)

    fig_split = go.Figure()
    fig_split.add_trace(go.Scatter(
        x=list(range(train_size)), y=scaled[:train_size].flatten(),
        name="Train", line=dict(color="#34d399")
    ))
    fig_split.add_trace(go.Scatter(
        x=list(range(train_size, len(scaled))), y=scaled[train_size:].flatten(),
        name="Test", line=dict(color="#e31937")
    ))
    fig_split.update_layout(
        title="Train / Test Split", template="plotly_dark", height=350,
        paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        font=dict(family="Rajdhani")
    )
    st.plotly_chart(fig_split, use_container_width=True)

    st.markdown(f"### Sequence Creation — Lookback Window: {window_size} days")
    st.markdown(f'<div class="info-box">📐 Each training sample uses the past <b>{window_size}</b> days of closing prices to predict the next day\'s price. This sliding window approach creates overlapping sequences for robust temporal learning.</div>', unsafe_allow_html=True)

    # Show window example
    example = pd.DataFrame({
        "Day": list(range(1, window_size + 2)),
        "Role": [f"Input t-{window_size - i}" for i in range(window_size)] + ["→ Target"]
    })
    st.dataframe(example.T, use_container_width=True)


# ─── Helper functions ─────────────────────────────────────────────────────────
def create_sequences(data, window):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

def build_rnn(units, dropout, lr, window):
    m = Sequential([
        SimpleRNN(units, return_sequences=True, input_shape=(window, 1)),
        Dropout(dropout),
        SimpleRNN(units),
        Dropout(dropout),
        Dense(1)
    ])
    m.compile(optimizer=Adam(lr), loss="mse")
    return m

def build_lstm(units, dropout, lr, window):
    m = Sequential([
        LSTM(units, return_sequences=True, input_shape=(window, 1)),
        Dropout(dropout),
        LSTM(units),
        Dropout(dropout),
        Dense(1)
    ])
    m.compile(optimizer=Adam(lr), loss="mse")
    return m

def evaluate_model(y_true, y_pred, label):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"Model": label, "MSE": round(mse, 4), "RMSE": round(rmse, 4),
            "MAE": round(mae, 4), "R²": round(r2, 4)}

def predict_n_days(model, last_seq, scaler, n, window):
    seq = last_seq.copy()
    preds = []
    for _ in range(n):
        inp = seq[-window:].reshape(1, window, 1)
        p = model.predict(inp, verbose=0)[0, 0]
        preds.append(p)
        seq = np.append(seq, p)
    return scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()


# ══════════════════════════════════════════════════════════
# TAB 3 — MODEL TRAINING
# ══════════════════════════════════════════════════════════
with tab3:
    st.markdown("<h2>Model Training</h2>", unsafe_allow_html=True)

    st.markdown("### Architecture Overview")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**SimpleRNN**")
        st.code(f"""
SimpleRNN({units}, return_sequences=True)
Dropout({dropout})
SimpleRNN({units})
Dropout({dropout})
Dense(1)

Optimizer: Adam(lr={lr})
Loss: MSE
        """, language="python")
    with col2:
        st.markdown("**LSTM**")
        st.code(f"""
LSTM({units}, return_sequences=True)
Dropout({dropout})
LSTM({units})
Dropout({dropout})
Dense(1)

Optimizer: Adam(lr={lr})
Loss: MSE
        """, language="python")

    st.markdown('<div class="info-box">💡 <b>Why LSTM over SimpleRNN?</b> LSTM uses gating mechanisms (input, forget, output gates) to preserve long-range dependencies, tackling the vanishing gradient problem that plagues SimpleRNN on longer sequences.</div>', unsafe_allow_html=True)

    if run_btn:
        # Prepare data
        df_clean2 = df[["Adj Close"]].copy()
        df_clean2.ffill(inplace=True)
        data = df_clean2["Adj Close"].values.reshape(-1, 1)
        scaler2 = MinMaxScaler()
        scaled2 = scaler2.fit_transform(data)

        split = int(len(scaled2) * (1 - test_split / 100))
        train_data = scaled2[:split]
        test_data = scaled2[split - window_size:]

        X_train, y_train = create_sequences(train_data, window_size)
        X_test, y_test = create_sequences(test_data, window_size)

        X_train = X_train.reshape(-1, window_size, 1)
        X_test = X_test.reshape(-1, window_size, 1)

        es = EarlyStopping(patience=10, restore_best_weights=True)

        # Train SimpleRNN
        st.markdown("### 🔄 Training SimpleRNN...")
        prog1 = st.progress(0)
        with st.spinner("Training SimpleRNN..."):
            rnn_model = build_rnn(units, dropout, lr, window_size)
            class RNNCallback(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    prog1.progress(int((epoch + 1) / epochs * 100))
            hist_rnn = rnn_model.fit(
                X_train, y_train,
                epochs=epochs, batch_size=batch_size,
                validation_split=0.1,
                callbacks=[es, RNNCallback()],
                verbose=0
            )
        st.success("✅ SimpleRNN Training Complete!")

        # Train LSTM
        st.markdown("### 🔄 Training LSTM...")
        prog2 = st.progress(0)
        with st.spinner("Training LSTM..."):
            lstm_model = build_lstm(units, dropout, lr, window_size)
            class LSTMCallback(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    prog2.progress(int((epoch + 1) / epochs * 100))
            hist_lstm = lstm_model.fit(
                X_train, y_train,
                epochs=epochs, batch_size=batch_size,
                validation_split=0.1,
                callbacks=[es, LSTMCallback()],
                verbose=0
            )
        st.success("✅ LSTM Training Complete!")

        # Loss curves
        st.markdown("### Training Loss Curves")
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(y=hist_rnn.history["loss"], name="RNN Train", line=dict(color="#e31937")))
        fig_loss.add_trace(go.Scatter(y=hist_rnn.history["val_loss"], name="RNN Val", line=dict(color="#e31937", dash="dot")))
        fig_loss.add_trace(go.Scatter(y=hist_lstm.history["loss"], name="LSTM Train", line=dict(color="#60a5fa")))
        fig_loss.add_trace(go.Scatter(y=hist_lstm.history["val_loss"], name="LSTM Val", line=dict(color="#60a5fa", dash="dot")))
        fig_loss.update_layout(
            template="plotly_dark", height=400,
            xaxis_title="Epoch", yaxis_title="MSE Loss",
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(family="Rajdhani")
        )
        st.plotly_chart(fig_loss, use_container_width=True)

        # Predictions
        rnn_pred = scaler2.inverse_transform(rnn_model.predict(X_test, verbose=0))
        lstm_pred = scaler2.inverse_transform(lstm_model.predict(X_test, verbose=0))
        actual = scaler2.inverse_transform(y_test.reshape(-1, 1))

        st.session_state["rnn_model"] = rnn_model
        st.session_state["lstm_model"] = lstm_model
        st.session_state["scaler"] = scaler2
        st.session_state["actual"] = actual
        st.session_state["rnn_pred"] = rnn_pred
        st.session_state["lstm_pred"] = lstm_pred
        st.session_state["scaled2"] = scaled2
        st.session_state["window_size"] = window_size
        st.session_state["hist_rnn"] = hist_rnn.history
        st.session_state["hist_lstm"] = hist_lstm.history
        st.session_state["trained"] = True

        st.markdown("### 📊 Model Evaluation Metrics")
        results = [
            evaluate_model(actual, rnn_pred, "SimpleRNN"),
            evaluate_model(actual, lstm_pred, "LSTM")
        ]
        res_df = pd.DataFrame(results)
        st.dataframe(res_df.style.highlight_min(subset=["MSE", "RMSE", "MAE"], color="#1a2a1a")
                                  .highlight_max(subset=["R²"], color="#1a2a1a"), use_container_width=True)

        st.markdown("⬆️ *Switch to **Results & Forecast** tab to see predictions and future forecasts.*")

    else:
        st.info("👈 Configure settings in the sidebar and click **TRAIN MODELS** to start.")


# ══════════════════════════════════════════════════════════
# TAB 4 — RESULTS & FORECAST
# ══════════════════════════════════════════════════════════
with tab4:
    st.markdown("<h2>Results & Multi-Day Forecast</h2>", unsafe_allow_html=True)

    if st.session_state.get("trained"):
        actual = st.session_state["actual"]
        rnn_pred = st.session_state["rnn_pred"]
        lstm_pred = st.session_state["lstm_pred"]
        rnn_model = st.session_state["rnn_model"]
        lstm_model = st.session_state["lstm_model"]
        scaler2 = st.session_state["scaler"]
        scaled2 = st.session_state["scaled2"]
        ws = st.session_state["window_size"]

        # Actual vs Predicted
        st.markdown("### Actual vs Predicted — Test Set")
        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(y=actual.flatten(), name="Actual", line=dict(color="#ffffff", width=2)))
        fig_pred.add_trace(go.Scatter(y=rnn_pred.flatten(), name="SimpleRNN", line=dict(color="#e31937", width=1.5, dash="dot")))
        fig_pred.add_trace(go.Scatter(y=lstm_pred.flatten(), name="LSTM", line=dict(color="#60a5fa", width=1.5, dash="dash")))
        fig_pred.update_layout(
            template="plotly_dark", height=450,
            xaxis_title="Test Day Index", yaxis_title="Price (USD)",
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(family="Rajdhani")
        )
        st.plotly_chart(fig_pred, use_container_width=True)

        # Metrics comparison
        st.markdown("### Performance Comparison")
        results = [
            evaluate_model(actual, rnn_pred, "SimpleRNN"),
            evaluate_model(actual, lstm_pred, "LSTM")
        ]
        res_df = pd.DataFrame(results)
        col1, col2, col3, col4 = st.columns(4)
        for i, m in enumerate(["MSE", "RMSE", "MAE", "R²"]):
            rnn_val = res_df.loc[res_df["Model"] == "SimpleRNN", m].values[0]
            lstm_val = res_df.loc[res_df["Model"] == "LSTM", m].values[0]
            with [col1, col2, col3, col4][i]:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{m}</div>
                    <div style="margin-top:8px; font-family:Rajdhani; color:#9ca3af;">RNN: <span style="color:#e31937; font-weight:bold;">{rnn_val}</span></div>
                    <div style="font-family:Rajdhani; color:#9ca3af;">LSTM: <span style="color:#60a5fa; font-weight:bold;">{lstm_val}</span></div>
                </div>
                """, unsafe_allow_html=True)

        # Multi-day forecast
        st.markdown("### 🔮 Future Price Forecast")
        last_seq = scaled2[-ws:].flatten()

        for n in horizons:
            rnn_future = predict_n_days(rnn_model, last_seq, scaler2, n, ws)
            lstm_future = predict_n_days(lstm_model, last_seq, scaler2, n, ws)

            st.markdown(f"#### {n}-Day Ahead Forecast")
            days = [f"Day +{i+1}" for i in range(n)]
            fig_fut = go.Figure()
            fig_fut.add_trace(go.Scatter(x=days, y=rnn_future, name="SimpleRNN",
                                         mode="lines+markers", line=dict(color="#e31937"),
                                         marker=dict(size=8)))
            fig_fut.add_trace(go.Scatter(x=days, y=lstm_future, name="LSTM",
                                          mode="lines+markers", line=dict(color="#60a5fa"),
                                          marker=dict(size=8)))
            fig_fut.update_layout(
                template="plotly_dark", height=320,
                yaxis_title="Predicted Price (USD)",
                paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                font=dict(family="Rajdhani")
            )
            st.plotly_chart(fig_fut, use_container_width=True)

            fdf = pd.DataFrame({"Day": days, "SimpleRNN ($)": rnn_future.round(2),
                                 "LSTM ($)": lstm_future.round(2)})
            st.dataframe(fdf, use_container_width=True)

        # Residual analysis
        st.markdown("### Residual Analysis")
        rnn_resid = actual.flatten() - rnn_pred.flatten()
        lstm_resid = actual.flatten() - lstm_pred.flatten()
        fig_resid = go.Figure()
        fig_resid.add_trace(go.Scatter(y=rnn_resid, name="RNN Residuals",
                                        mode="markers", marker=dict(color="#e31937", size=3, opacity=0.5)))
        fig_resid.add_trace(go.Scatter(y=lstm_resid, name="LSTM Residuals",
                                        mode="markers", marker=dict(color="#60a5fa", size=3, opacity=0.5)))
        fig_resid.add_hline(y=0, line_dash="dash", line_color="white")
        fig_resid.update_layout(
            template="plotly_dark", height=350,
            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(family="Rajdhani")
        )
        st.plotly_chart(fig_resid, use_container_width=True)

        # Conclusion
        best = "LSTM" if res_df.loc[res_df["Model"] == "LSTM", "RMSE"].values[0] < res_df.loc[res_df["Model"] == "SimpleRNN", "RMSE"].values[0] else "SimpleRNN"
        st.markdown(f"""
        <div class="info-box">
        📝 <b>Conclusion:</b> <b>{best}</b> achieved lower RMSE on this dataset configuration.
        LSTM's gating mechanism typically handles long-range dependencies in stock prices better than SimpleRNN.
        Improving further: add sentiment analysis, macro indicators, or try Transformer-based models.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("🚀 Train models first using the **Model Training** tab.")


# ══════════════════════════════════════════════════════════
# TAB 5 — GRID SEARCH
# ══════════════════════════════════════════════════════════
with tab5:
    st.markdown("<h2>Hyperparameter Tuning — Grid Search</h2>", unsafe_allow_html=True)

    st.markdown('<div class="info-box">⚠️ Grid search trains multiple models. For speed, it uses a subset (last 500 samples) and fewer epochs (10). Increase for production use.</div>', unsafe_allow_html=True)

    param_units = st.multiselect("Units", [32, 64, 128], default=[32, 64])
    param_dropout = st.multiselect("Dropout", [0.1, 0.2, 0.3], default=[0.1, 0.2])
    param_lr = st.multiselect("Learning Rate", [0.001, 0.0005], default=[0.001])
    grid_ws = st.slider("Window Size (Grid)", 30, 90, 60, 10)
    grid_epochs = st.slider("Grid Search Epochs", 5, 30, 10, 5)
    model_type = st.radio("Model Type", ["LSTM", "SimpleRNN"])

    if run_grid:
        df_gs = df[["Adj Close"]].copy().ffill()
        data_gs = df_gs["Adj Close"].values[-800:].reshape(-1, 1)
        sc_gs = MinMaxScaler()
        sc_gs.fit_transform(data_gs)
        scaled_gs = sc_gs.transform(data_gs)

        split_gs = int(len(scaled_gs) * 0.8)
        X_tr, y_tr = create_sequences(scaled_gs[:split_gs], grid_ws)
        X_te, y_te = create_sequences(scaled_gs[split_gs - grid_ws:], grid_ws)
        X_tr = X_tr.reshape(-1, grid_ws, 1)
        X_te = X_te.reshape(-1, grid_ws, 1)

        combos = list(itertools.product(param_units, param_dropout, param_lr))
        total = len(combos)
        st.markdown(f"Running **{total}** combinations...")
        prog = st.progress(0)
        results_grid = []

        for i, (u, d, l) in enumerate(combos):
            tf.keras.backend.clear_session()
            if model_type == "LSTM":
                m = build_lstm(u, d, l, grid_ws)
            else:
                m = build_rnn(u, d, l, grid_ws)
            m.fit(X_tr, y_tr, epochs=grid_epochs, batch_size=32, verbose=0,
                  callbacks=[EarlyStopping(patience=3)])
            pred = m.predict(X_te, verbose=0)
            rmse = np.sqrt(mean_squared_error(y_te, pred))
            results_grid.append({"Units": u, "Dropout": d, "LR": l, "RMSE": round(rmse, 6)})
            prog.progress(int((i + 1) / total * 100))

        gs_df = pd.DataFrame(results_grid).sort_values("RMSE")
        st.markdown("### Grid Search Results (sorted by RMSE)")
        st.dataframe(gs_df, use_container_width=True)

        best_row = gs_df.iloc[0]
        st.markdown(f"""
        <div class="info-box">
        🏆 <b>Best Config:</b> Units={int(best_row['Units'])}, Dropout={best_row['Dropout']}, 
        LR={best_row['LR']} → RMSE = <b>{best_row['RMSE']}</b>
        </div>
        """, unsafe_allow_html=True)

        fig_gs = px.scatter(gs_df, x="Units", y="RMSE", color="Dropout",
                            size_max=15, template="plotly_dark",
                            color_continuous_scale="Reds")
        fig_gs.update_layout(paper_bgcolor="#0d1117", height=400, font=dict(family="Rajdhani"))
        st.plotly_chart(fig_gs, use_container_width=True)
    else:
        st.info("👈 Select parameters and click **RUN GRID SEARCH**.")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center; color:#4b5563; font-family:Rajdhani; font-size:0.9rem; padding:20px 0;'>
    ⚡ Tesla Stock Predictor · Built with Streamlit + TensorFlow · SimpleRNN vs LSTM
</div>
""", unsafe_allow_html=True)
