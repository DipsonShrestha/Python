# Module 6: Deep Learning - Homework Solutions

## Solution Set 1: Neural Networks Basics

### Problem 1.1: Build simple neural network
```python
import tensorflow as tf
from tensorflow import keras
import numpy as np

model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(20,)),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
print(model.summary())
```

### Problem 1.2: Train neural network
```python
X = np.random.randn(1000, 20)
y = np.random.randint(0, 2, 1000)

history = model.fit(X, y, epochs=10, batch_size=32, 
                   validation_split=0.2, verbose=0)
print(f"Final accuracy: {history.history['accuracy'][-1]:.4f}")
```

### Problem 1.3: Evaluate model
```python
X_test = np.random.randn(200, 20)
y_test = np.random.randint(0, 2, 200)

loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy:.4f}")
```

### Problem 1.4: Make predictions
```python
X_sample = np.random.randn(5, 20)
predictions = model.predict(X_sample)
print(f"Predictions: {predictions.flatten()}")
```

### Problem 1.5: Dropout regularization
```python
model = keras.Sequential([
    keras.layers.Dense(128, activation='relu', input_shape=(20,)),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
```

---

## Solution Set 2: Convolutional Neural Networks

### Problem 2.1: Build CNN
```python
from tensorflow.keras.datasets import mnist

model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', 
             metrics=['accuracy'])
```

### Problem 2.2: Load and preprocess MNIST
```python
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255
X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255
```

### Problem 2.3: Train CNN on MNIST
```python
history = model.fit(X_train, y_train, epochs=5, batch_size=32,
                   validation_split=0.2, verbose=1)
```

### Problem 2.4: Evaluate CNN
```python
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy:.4f}")
```

### Problem 2.5: Batch normalization
```python
model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])
```

---

## Solution Set 3: Recurrent Neural Networks

### Problem 3.1: Build LSTM
```python
model = keras.Sequential([
    keras.layers.LSTM(64, activation='relu', input_shape=(10, 5)),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
```

### Problem 3.2: Sequence prediction
```python
X = np.random.randn(100, 10, 5)  # 100 sequences, 10 timesteps, 5 features
y = np.random.randn(100, 1)

model.fit(X, y, epochs=10, batch_size=32, verbose=0)
```

### Problem 3.3: GRU layer
```python
model = keras.Sequential([
    keras.layers.GRU(64, activation='relu', input_shape=(10, 5)),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1)
])
```

### Problem 3.4: Stacked LSTM
```python
model = keras.Sequential([
    keras.layers.LSTM(64, activation='relu', return_sequences=True, 
                     input_shape=(10, 5)),
    keras.layers.LSTM(32, activation='relu'),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1)
])
```

### Problem 3.5: Time series forecasting
```python
model = keras.Sequential([
    keras.layers.LSTM(50, activation='relu', input_shape=(30, 1)),
    keras.layers.Dense(25, activation='relu'),
    keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')
```

---

## Solution Set 4: Advanced Techniques

### Problem 4.1: Early stopping
```python
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=5, restore_best_weights=True
)

X = np.random.randn(1000, 20)
y = np.random.randint(0, 2, 1000)

model.fit(X, y, epochs=50, batch_size=32, 
         validation_split=0.2, callbacks=[early_stop])
```

### Problem 4.2: Learning rate scheduling
```python
lr_schedule = keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=0.001, decay_steps=1000, decay_rate=0.96
)
optimizer = keras.optimizers.Adam(learning_rate=lr_schedule)
model.compile(optimizer=optimizer, loss='mse')
```

### Problem 4.3: Model checkpointing
```python
checkpoint = keras.callbacks.ModelCheckpoint(
    'best_model.h5', monitor='val_accuracy', save_best_only=True
)

model.fit(X, y, epochs=20, callbacks=[checkpoint])
```

### Problem 4.4: Data augmentation
```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=20, width_shift_range=0.2, 
    height_shift_range=0.2, horizontal_flip=True
)
```

### Problem 4.5: Transfer learning
```python
base_model = keras.applications.VGG16(
    weights='imagenet', include_top=False, input_shape=(224, 224, 3)
)

model = keras.Sequential([
    base_model,
    keras.layers.Flatten(),
    keras.layers.Dense(256, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

for layer in base_model.layers:
    layer.trainable = False
```

---

## Key Takeaways
✓ Neural networks: Dense layers for general tasks
✓ CNNs: Best for image data
✓ RNNs: Best for sequential data
✓ Regularization prevents overfitting
✓ Transfer learning accelerates training
