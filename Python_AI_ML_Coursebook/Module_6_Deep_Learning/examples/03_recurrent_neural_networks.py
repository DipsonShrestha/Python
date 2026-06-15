# Module 6: Deep Learning - Example 3
# Recurrent Neural Networks (RNN) and LSTM for Sequence Modeling

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import pandas as pd

# ====================================================
# === 1. GENERATING SYNTHETIC TIME SERIES DATA ===
# ====================================================
"""
We'll create synthetic time series data with patterns for forecasting.
Sequence-to-sequence learning is crucial for temporal data.
"""

np.random.seed(42)
# Generate time series: sine wave with trend and noise
t = np.arange(500)
trend = 0.1 * t
seasonal = 10 * np.sin(2 * np.pi * t / 50)
noise = np.random.normal(0, 1, 500)
time_series = trend + seasonal + noise

# Split into train and test
train_size = int(0.8 * len(time_series))
train_data = time_series[:train_size]
test_data = time_series[train_size:]

# Visualization
plt.figure(figsize=(12, 5))
plt.plot(t[:train_size], train_data, label='Training Data', linewidth=2)
plt.plot(t[train_size:], test_data, label='Test Data', linewidth=2)
plt.xlabel('Time Steps')
plt.ylabel('Value')
plt.title('Synthetic Time Series for LSTM Training', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# ====================================================
# === 2. PREPARING DATA FOR SEQUENTIAL MODELS ===
# ====================================================
"""
Convert 1D time series into sequences (sliding windows).
Each sequence predicts the next value.
"""

def create_sequences(data, seq_length):
    """Create sequences for LSTM training"""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

seq_length = 20  # Use 20 previous values to predict next
X_train, y_train = create_sequences(train_data, seq_length)
X_test, y_test = create_sequences(test_data, seq_length)

print(f"Training sequences shape: {X_train.shape}")
print(f"Training targets shape: {y_train.shape}")
print(f"Test sequences shape: {X_test.shape}")

# Normalize data
train_mean = np.mean(train_data)
train_std = np.std(train_data)
X_train_norm = (X_train - train_mean) / train_std
X_test_norm = (X_test - train_mean) / train_std
y_train_norm = (y_train - train_mean) / train_std
y_test_norm = (y_test - train_mean) / train_std

# Add channel dimension for LSTM
X_train_norm = X_train_norm.reshape((X_train_norm.shape[0], X_train_norm.shape[1], 1))
X_test_norm = X_test_norm.reshape((X_test_norm.shape[0], X_test_norm.shape[1], 1))

# ====================================================
# === 3. SIMPLE RNN ARCHITECTURE ===
# ====================================================
"""
A simple RNN processes sequences one step at a time,
but suffers from vanishing gradient problem.
"""

model_simple_rnn = models.Sequential([
    layers.SimpleRNN(64, activation='relu', input_shape=(seq_length, 1)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1)
])

model_simple_rnn.compile(optimizer='adam', loss='mse', metrics=['mae'])

print("\n=== Simple RNN Architecture ===")
model_simple_rnn.summary()

history_simple = model_simple_rnn.fit(X_train_norm, y_train_norm, epochs=10,
                                     batch_size=32, validation_split=0.2, verbose=1)

# ====================================================
# === 4. LSTM (LONG SHORT-TERM MEMORY) ===
# ====================================================
"""
LSTMs overcome RNN limitations using memory cells and gates,
allowing learning of long-term dependencies.
"""

model_lstm = models.Sequential([
    layers.LSTM(64, activation='relu', input_shape=(seq_length, 1), return_sequences=False),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1)
])

model_lstm.compile(optimizer='adam', loss='mse', metrics=['mae'])

print("\n=== LSTM Architecture ===")
model_lstm.summary()

history_lstm = model_lstm.fit(X_train_norm, y_train_norm, epochs=10,
                             batch_size=32, validation_split=0.2, verbose=1)

# ====================================================
# === 5. STACKED LSTM (MULTIPLE LSTM LAYERS) ===
# ====================================================
"""
Stacking multiple LSTM layers increases model capacity
for capturing complex temporal patterns.
"""

model_stacked_lstm = models.Sequential([
    layers.LSTM(64, activation='relu', input_shape=(seq_length, 1), 
               return_sequences=True),
    layers.LSTM(32, activation='relu', return_sequences=False),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1)
])

model_stacked_lstm.compile(optimizer='adam', loss='mse', metrics=['mae'])

print("\n=== Stacked LSTM Architecture ===")
model_stacked_lstm.summary()

history_stacked = model_stacked_lstm.fit(X_train_norm, y_train_norm, epochs=10,
                                        batch_size=32, validation_split=0.2, verbose=1)

# ====================================================
# === 6. GRU (GATED RECURRENT UNIT) ===
# ====================================================
"""
GRUs are simpler than LSTMs but often perform similarly
with fewer parameters and faster training.
"""

model_gru = models.Sequential([
    layers.GRU(64, activation='relu', input_shape=(seq_length, 1), 
              return_sequences=True),
    layers.GRU(32, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1)
])

model_gru.compile(optimizer='adam', loss='mse', metrics=['mae'])

print("\n=== GRU Architecture ===")
model_gru.summary()

history_gru = model_gru.fit(X_train_norm, y_train_norm, epochs=10,
                           batch_size=32, validation_split=0.2, verbose=1)

# ====================================================
# === 7. TRAINING HISTORY COMPARISON ===
# ====================================================
"""
Compare training dynamics across different architectures.
"""

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss comparison
axes[0].plot(history_simple.history['loss'], label='Simple RNN', linewidth=2)
axes[0].plot(history_lstm.history['loss'], label='LSTM', linewidth=2)
axes[0].plot(history_stacked.history['loss'], label='Stacked LSTM', linewidth=2)
axes[0].plot(history_gru.history['loss'], label='GRU', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Training Loss (MSE)')
axes[0].set_title('Model Comparison - Training Loss', fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Validation loss comparison
axes[1].plot(history_simple.history['val_loss'], label='Simple RNN', linewidth=2)
axes[1].plot(history_lstm.history['val_loss'], label='LSTM', linewidth=2)
axes[1].plot(history_stacked.history['val_loss'], label='Stacked LSTM', linewidth=2)
axes[1].plot(history_gru.history['val_loss'], label='GRU', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Validation Loss (MSE)')
axes[1].set_title('Model Comparison - Validation Loss', fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ====================================================
# === 8. PREDICTIONS AND EVALUATION ===
# ====================================================
"""
Evaluate models on test data and visualize predictions.
"""

# Get predictions
y_pred_simple = model_simple_rnn.predict(X_test_norm)
y_pred_lstm = model_lstm.predict(X_test_norm)
y_pred_stacked = model_stacked_lstm.predict(X_test_norm)
y_pred_gru = model_gru.predict(X_test_norm)

# Denormalize predictions
y_test_denorm = y_test_norm * train_std + train_mean
y_pred_simple_denorm = y_pred_simple.flatten() * train_std + train_mean
y_pred_lstm_denorm = y_pred_lstm.flatten() * train_std + train_mean
y_pred_stacked_denorm = y_pred_stacked.flatten() * train_std + train_mean
y_pred_gru_denorm = y_pred_gru.flatten() * train_std + train_mean

# Calculate RMSE
from sklearn.metrics import mean_squared_error
rmse_simple = np.sqrt(mean_squared_error(y_test_denorm, y_pred_simple_denorm))
rmse_lstm = np.sqrt(mean_squared_error(y_test_denorm, y_pred_lstm_denorm))
rmse_stacked = np.sqrt(mean_squared_error(y_test_denorm, y_pred_stacked_denorm))
rmse_gru = np.sqrt(mean_squared_error(y_test_denorm, y_pred_gru_denorm))

print("\n=== Model Evaluation (Test RMSE) ===")
print(f"Simple RNN: {rmse_simple:.4f}")
print(f"LSTM: {rmse_lstm:.4f}")
print(f"Stacked LSTM: {rmse_stacked:.4f}")
print(f"GRU: {rmse_gru:.4f}")

# ====================================================
# === 9. VISUALIZATION: PREDICTIONS VS ACTUAL ===
# ====================================================
"""
Plot predictions vs actual values to see model performance visually.
"""

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

test_range = range(len(y_test_denorm))

# Simple RNN
axes[0, 0].plot(test_range, y_test_denorm, label='Actual', linewidth=2)
axes[0, 0].plot(test_range, y_pred_simple_denorm, label='Predicted', linewidth=2, alpha=0.8)
axes[0, 0].set_title(f'Simple RNN (RMSE: {rmse_simple:.4f})', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# LSTM
axes[0, 1].plot(test_range, y_test_denorm, label='Actual', linewidth=2)
axes[0, 1].plot(test_range, y_pred_lstm_denorm, label='Predicted', linewidth=2, alpha=0.8)
axes[0, 1].set_title(f'LSTM (RMSE: {rmse_lstm:.4f})', fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Stacked LSTM
axes[1, 0].plot(test_range, y_test_denorm, label='Actual', linewidth=2)
axes[1, 0].plot(test_range, y_pred_stacked_denorm, label='Predicted', linewidth=2, alpha=0.8)
axes[1, 0].set_title(f'Stacked LSTM (RMSE: {rmse_stacked:.4f})', fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# GRU
axes[1, 1].plot(test_range, y_test_denorm, label='Actual', linewidth=2)
axes[1, 1].plot(test_range, y_pred_gru_denorm, label='Predicted', linewidth=2, alpha=0.8)
axes[1, 1].set_title(f'GRU (RMSE: {rmse_gru:.4f})', fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ====================================================
# === 10. BIDIRECTIONAL LSTM ===
# ====================================================
"""
Bidirectional LSTMs process sequences in both directions,
useful when future context helps predict past events.
"""

model_bidirectional = models.Sequential([
    layers.Bidirectional(layers.LSTM(64, activation='relu', return_sequences=True),
                        input_shape=(seq_length, 1)),
    layers.Bidirectional(layers.LSTM(32, activation='relu')),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1)
])

model_bidirectional.compile(optimizer='adam', loss='mse', metrics=['mae'])

print("\n=== Bidirectional LSTM Architecture ===")
model_bidirectional.summary()

history_bidirectional = model_bidirectional.fit(X_train_norm, y_train_norm, epochs=10,
                                               batch_size=32, validation_split=0.2, verbose=1)

y_pred_bidirectional = model_bidirectional.predict(X_test_norm)
y_pred_bidirectional_denorm = y_pred_bidirectional.flatten() * train_std + train_mean
rmse_bidirectional = np.sqrt(mean_squared_error(y_test_denorm, y_pred_bidirectional_denorm))

print(f"\nBidirectional LSTM Test RMSE: {rmse_bidirectional:.4f}")

print("\n✓ Recurrent Neural Networks Complete")
