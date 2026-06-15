"""
Module 6: Example 1 - Neural Networks Fundamentals
=================================================
Master fundamental deep learning with neural networks.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

print("=" * 70)
print("MODULE 6: DEEP LEARNING - NEURAL NETWORKS FUNDAMENTALS")
print("=" * 70)

# ============================================================================
# 1. SIMPLE FEEDFORWARD NEURAL NETWORK
# ============================================================================

print("\n" + "=" * 70)
print("1. SIMPLE FEEDFORWARD NEURAL NETWORK")
print("=" * 70)

# Generate synthetic classification data
np.random.seed(42)
X = np.random.randn(1000, 20)
y = (np.sum(X[:, :5], axis=1) > 0).astype(int)

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build model
model = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(20,)),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')
])

# Compile
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("\nModel Summary:")
model.summary()

# Train
print("\nTraining model...")
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=0)

print("✓ Model trained")

# Evaluate
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# ============================================================================
# 2. MULTI-CLASS CLASSIFICATION
# ============================================================================

print("\n" + "=" * 70)
print("2. MULTI-CLASS CLASSIFICATION")
print("=" * 70)

# Generate multi-class data (3 classes)
np.random.seed(42)
n_samples = 1500
n_features = 20
n_classes = 3

X = np.random.randn(n_samples, n_features)
y = np.random.randint(0, n_classes, n_samples)

# Add class-specific patterns
for i in range(n_classes):
    X[y == i, :3] += i * 2

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build model
model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(n_features,)),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dense(n_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("\nTraining multi-class model...")
history = model.fit(X_train, y_train, epochs=15, batch_size=32, validation_split=0.2, verbose=0)

# Evaluate
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_accuracy:.4f}")

# Predictions
y_pred = model.predict(X_test, verbose=0).argmax(axis=1)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ============================================================================
# 3. REGRESSION WITH NEURAL NETWORKS
# ============================================================================

print("\n" + "=" * 70)
print("3. NEURAL NETWORK REGRESSION")
print("=" * 70)

# Generate regression data
np.random.seed(42)
X = np.random.uniform(-10, 10, (1000, 1))
y = np.sin(X) * 10 + np.random.normal(0, 1, (1000, 1))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build regression model
reg_model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(1,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1)
])

reg_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

print("Training regression model...")
history = reg_model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=0)

# Evaluate
test_loss, test_mae = reg_model.evaluate(X_test, y_test, verbose=0)
print(f"Test MSE: {test_loss:.4f}")
print(f"Test MAE: {test_mae:.4f}")

# ============================================================================
# 4. CONVOLUTIONAL NEURAL NETWORK (CNN) BASICS
# ============================================================================

print("\n" + "=" * 70)
print("4. CONVOLUTIONAL NEURAL NETWORK (CNN)")
print("=" * 70)

# Generate synthetic image data (28x28)
np.random.seed(42)
X_images = np.random.randn(1000, 28, 28, 1)
y_images = np.random.randint(0, 10, 1000)

X_train_img, X_test_img, y_train_img, y_test_img = train_test_split(
    X_images, y_images, test_size=0.2, random_state=42
)

# Build CNN
cnn_model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

cnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("\nCNN Model Summary:")
cnn_model.summary()

print("\nTraining CNN...")
history = cnn_model.fit(X_train_img, y_train_img, epochs=5, batch_size=32, 
                        validation_split=0.2, verbose=0)

test_loss, test_accuracy = cnn_model.evaluate(X_test_img, y_test_img, verbose=0)
print(f"CNN Test Accuracy: {test_accuracy:.4f}")

# ============================================================================
# 5. RECURRENT NEURAL NETWORK (RNN) BASICS
# ============================================================================

print("\n" + "=" * 70)
print("5. RECURRENT NEURAL NETWORK (RNN)")
print("=" * 70)

# Generate sequence data
np.random.seed(42)
sequence_length = 20
n_sequences = 500

X_seq = np.random.randn(n_sequences, sequence_length, 1)
y_seq = (np.mean(X_seq, axis=(1, 2)) > 0).astype(int)

X_train_seq, X_test_seq, y_train_seq, y_test_seq = train_test_split(
    X_seq, y_seq, test_size=0.2, random_state=42
)

# Build RNN
rnn_model = keras.Sequential([
    layers.LSTM(64, return_sequences=True, input_shape=(sequence_length, 1)),
    layers.Dropout(0.2),
    layers.LSTM(32),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

rnn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("Training RNN...")
history = rnn_model.fit(X_train_seq, y_train_seq, epochs=10, batch_size=32, 
                        validation_split=0.2, verbose=0)

test_loss, test_accuracy = rnn_model.evaluate(X_test_seq, y_test_seq, verbose=0)
print(f"RNN Test Accuracy: {test_accuracy:.4f}")

# ============================================================================
# 6. ACTIVATION FUNCTIONS COMPARISON
# ============================================================================

print("\n" + "=" * 70)
print("6. ACTIVATION FUNCTIONS COMPARISON")
print("=" * 70)

# Generate data
X_data = np.random.randn(500, 10)
y_data = (np.sum(X_data, axis=1) > 0).astype(int)

X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_data, y_data, test_size=0.2)

activations = ['relu', 'tanh', 'sigmoid', 'elu']

for activation in activations:
    model = keras.Sequential([
        layers.Dense(64, activation=activation, input_shape=(10,)),
        layers.Dense(32, activation=activation),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    history = model.fit(X_train_d, y_train_d, epochs=20, batch_size=32, 
                       validation_split=0.2, verbose=0)
    
    _, test_acc = model.evaluate(X_test_d, y_test_d, verbose=0)
    print(f"Activation: {activation:8s} | Test Accuracy: {test_acc:.4f}")

# ============================================================================
# 7. DROPOUT FOR REGULARIZATION
# ============================================================================

print("\n" + "=" * 70)
print("7. DROPOUT FOR REGULARIZATION")
print("=" * 70)

X_reg = np.random.randn(1000, 50)
y_reg = (np.sum(X_reg[:, :10], axis=1) > 0).astype(int)

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2)

# Without dropout
model_no_dropout = keras.Sequential([
    layers.Dense(256, activation='relu', input_shape=(50,)),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
model_no_dropout.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_no_drop = model_no_dropout.fit(X_train_r, y_train_r, epochs=50, batch_size=32, 
                                       validation_split=0.2, verbose=0)

# With dropout
model_with_dropout = keras.Sequential([
    layers.Dense(256, activation='relu', input_shape=(50,)),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])
model_with_dropout.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_with_drop = model_with_dropout.fit(X_train_r, y_train_r, epochs=50, batch_size=32, 
                                           validation_split=0.2, verbose=0)

_, acc_no_drop = model_no_dropout.evaluate(X_test_r, y_test_r, verbose=0)
_, acc_with_drop = model_with_dropout.evaluate(X_test_r, y_test_r, verbose=0)

print(f"Without Dropout Test Accuracy: {acc_no_drop:.4f}")
print(f"With Dropout Test Accuracy: {acc_with_drop:.4f}")

# ============================================================================
# 8. PRACTICAL EXAMPLE: MNIST-LIKE DIGIT CLASSIFICATION
# ============================================================================

print("\n" + "=" * 70)
print("8. PRACTICAL EXAMPLE: DIGIT CLASSIFICATION")
print("=" * 70)

# Generate synthetic digit-like data
np.random.seed(42)
n_train = 6000
n_test = 1000

X_digits = np.random.randn(n_train + n_test, 28, 28)
# Add class-specific patterns
for i in range(n_train + n_test):
    digit = np.random.randint(0, 10)
    X_digits[i] += digit * 0.5

y_digits = np.random.randint(0, 10, n_train + n_test)

X_digits = X_digits.reshape(-1, 28, 28, 1) / 10
X_train_d, X_test_d = X_digits[:n_train], X_digits[n_train:]
y_train_d, y_test_d = y_digits[:n_train], y_digits[n_train:]

# Build model
digit_model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

digit_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', 
                   metrics=['accuracy'])

print("Training digit classifier...")
history = digit_model.fit(X_train_d, y_train_d, epochs=5, batch_size=32, 
                         validation_split=0.2, verbose=0)

test_loss, test_acc = digit_model.evaluate(X_test_d, y_test_d, verbose=0)
print(f"Test Accuracy: {test_acc:.4f}")

print("\n" + "=" * 70)
print("✓ Module 6 Example 1 Completed!")
print("=" * 70)
