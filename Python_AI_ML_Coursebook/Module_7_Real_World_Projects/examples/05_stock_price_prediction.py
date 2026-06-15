# Module 7: Real-World Projects - Project 5
# Stock Price Prediction using Time Series Analysis

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("=" * 60)
print("PROJECT 5: STOCK PRICE PREDICTION")
print("=" * 60)

# ====================================================
# === 1. CREATE SYNTHETIC STOCK PRICE DATA ===
# ====================================================
print("\n1. CREATING SYNTHETIC STOCK PRICE DATA")
print("-" * 60)

np.random.seed(42)
dates = pd.date_range(start='2023-01-01', periods=252, freq='D')  # 1 year of trading days
returns = np.random.normal(0.001, 0.02, 252)  # Random returns
prices = 100 * np.exp(np.cumsum(returns))

df_stock = pd.DataFrame({
    'Date': dates,
    'Close': prices
})

# Add some technical indicators
df_stock['SMA_10'] = df_stock['Close'].rolling(window=10).mean()
df_stock['SMA_30'] = df_stock['Close'].rolling(window=30).mean()
df_stock['Volatility'] = df_stock['Close'].rolling(window=20).std()

print(f"Data shape: {df_stock.shape}")
print(df_stock.head(10))

# Visualize
plt.figure(figsize=(12, 6))
plt.plot(df_stock['Date'], df_stock['Close'], label='Close Price', linewidth=2)
plt.plot(df_stock['Date'], df_stock['SMA_10'], label='10-day SMA', linewidth=1.5, alpha=0.7)
plt.plot(df_stock['Date'], df_stock['SMA_30'], label='30-day SMA', linewidth=1.5, alpha=0.7)
plt.xlabel('Date')
plt.ylabel('Price ($)')
plt.title('Stock Price with Moving Averages', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# ====================================================
# === 2. FEATURE ENGINEERING ===
# ====================================================
print("\n2. FEATURE ENGINEERING")
print("-" * 60)

# Create additional features
df_stock['Daily_Return'] = df_stock['Close'].pct_change()
df_stock['Price_Change'] = df_stock['Close'].diff()
df_stock['Momentum'] = df_stock['Close'] - df_stock['Close'].shift(5)

# Drop NaN values
df_stock = df_stock.dropna()

print("Features created:")
print(f"  Columns: {list(df_stock.columns)}")
print(f"  Data shape: {df_stock.shape}")

# ====================================================
# === 3. DATA PREPARATION FOR LSTM ===
# ====================================================
print("\n3. DATA PREPARATION FOR LSTM")
print("-" * 60)

# Prepare features and target
features = ['Close', 'SMA_10', 'SMA_30', 'Volatility', 'Momentum']
X = df_stock[features].values
y = df_stock['Close'].values

# Normalize data
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
y_scaled = scaler.fit_transform(y.reshape(-1, 1))

# Create sequences
seq_length = 20

def create_sequences(data, target, seq_len):
    X_seq, y_seq = [], []
    for i in range(len(data) - seq_len):
        X_seq.append(data[i:i+seq_len])
        y_seq.append(target[i+seq_len])
    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = create_sequences(X_scaled, y_scaled, seq_length)

# Train-test split
split = int(0.8 * len(X_seq))
X_train = X_seq[:split]
y_train = y_seq[:split]
X_test = X_seq[split:]
y_test = y_seq[split:]

print(f"Training sequences: {X_train.shape}")
print(f"Test sequences: {X_test.shape}")

# ====================================================
# === 4. BUILD LSTM MODEL ===
# ====================================================
print("\n4. BUILDING LSTM MODEL")
print("-" * 60)

model = keras.Sequential([
    layers.LSTM(64, activation='relu', input_shape=(seq_length, 5), return_sequences=True),
    layers.Dropout(0.2),
    layers.LSTM(32, activation='relu', return_sequences=False),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
print(model.summary())

# ====================================================
# === 5. TRAIN MODEL ===
# ====================================================
print("\n5. TRAINING MODEL")
print("-" * 60)

history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# ====================================================
# === 6. TRAINING HISTORY ===
# ====================================================
print("\n6. TRAINING HISTORY")
print("-" * 60)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history['loss'], label='Training Loss')
axes[0].plot(history.history['val_loss'], label='Validation Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss (MSE)')
axes[0].set_title('Model Loss Over Epochs', fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['mae'], label='Training MAE')
axes[1].plot(history.history['val_mae'], label='Validation MAE')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('MAE')
axes[1].set_title('Model MAE Over Epochs', fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ====================================================
# === 7. MODEL EVALUATION ===
# ====================================================
print("\n7. MODEL EVALUATION")
print("-" * 60)

# Predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Inverse transform
y_train_actual = scaler.inverse_transform(y_train.reshape(-1, 1))
y_pred_train_actual = scaler.inverse_transform(y_pred_train)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
y_pred_test_actual = scaler.inverse_transform(y_pred_test)

# Metrics
train_rmse = np.sqrt(mean_squared_error(y_train_actual, y_pred_train_actual))
test_rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_test_actual))
train_mae = mean_absolute_error(y_train_actual, y_pred_train_actual)
test_mae = mean_absolute_error(y_test_actual, y_pred_test_actual)

print(f"Training RMSE: ${train_rmse:.4f}")
print(f"Test RMSE: ${test_rmse:.4f}")
print(f"Training MAE: ${train_mae:.4f}")
print(f"Test MAE: ${test_mae:.4f}")

# ====================================================
# === 8. PREDICTIONS VISUALIZATION ===
# ====================================================
print("\n8. PREDICTIONS VISUALIZATION")
print("-" * 60)

# Get indices
train_indices = range(len(y_train_actual))
test_indices = range(len(y_train_actual), len(y_train_actual) + len(y_test_actual))

plt.figure(figsize=(14, 6))
plt.plot(train_indices, y_train_actual, label='Training Actual', linewidth=2)
plt.plot(train_indices, y_pred_train_actual, label='Training Predicted', linewidth=2, alpha=0.8)
plt.plot(test_indices, y_test_actual, label='Test Actual', linewidth=2)
plt.plot(test_indices, y_pred_test_actual, label='Test Predicted', linewidth=2, alpha=0.8)
plt.axvline(x=len(train_indices), color='gray', linestyle='--', linewidth=2, alpha=0.5)
plt.xlabel('Sequence Index')
plt.ylabel('Stock Price ($)')
plt.title('LSTM Stock Price Predictions', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# ====================================================
# === 9. FUTURE PREDICTIONS ===
# ====================================================
print("\n9. FUTURE PRICE PREDICTIONS")
print("-" * 60)

# Use last sequence to predict next 5 days
last_sequence = X_scaled[-seq_length:]
future_predictions = []

for _ in range(5):
    next_pred = model.predict(last_sequence.reshape(1, seq_length, 5), verbose=0)
    future_predictions.append(next_pred[0, 0])
    
    # Update sequence for next prediction
    next_seq = last_sequence[1:]
    next_seq = np.vstack([next_seq, np.full((1, 5), next_pred[0, 0])])
    last_sequence = next_seq

# Inverse transform future predictions
future_prices = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))

print(f"Predicted next 5 days prices:")
for i, price in enumerate(future_prices):
    future_date = df_stock['Date'].iloc[-1] + timedelta(days=i+1)
    print(f"  {future_date.date()}: ${price[0]:.2f}")

# ====================================================
# === 10. PROJECT SUMMARY ===
# ====================================================
print("\n10. PROJECT SUMMARY")
print("-" * 60)
print(f"✓ Historical data: {len(df_stock)} trading days")
print(f"✓ Model: LSTM with 2 layers")
print(f"✓ Test RMSE: ${test_rmse:.2f}")
print(f"✓ Average prediction error: ${test_mae:.2f}")
print(f"✓ Successfully predicted stock price trends")

print("\n" + "=" * 60)
print("PROJECT 5 COMPLETE")
print("=" * 60)
