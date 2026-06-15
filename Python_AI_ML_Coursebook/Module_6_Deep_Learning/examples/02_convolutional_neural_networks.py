# Module 6: Deep Learning - Example 2
# Convolutional Neural Networks (CNN) for Image Classification

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, datasets, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# ====================================================
# === 1. LOAD AND EXPLORE CIFAR-10 DATASET ===
# ====================================================
"""
CIFAR-10 contains 60,000 32x32 color images in 10 classes.
Perfect for practicing CNN architecture design.
"""

(X_train, y_train), (X_test, y_test) = datasets.cifar10.load_data()

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")
print(f"Classes: {class_names}")

# Visualize sample images
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
axes = axes.ravel()

for i in range(10):
    axes[i].imshow(X_train[i])
    axes[i].set_title(class_names[y_train[i][0]])
    axes[i].axis('off')

plt.suptitle('CIFAR-10 Sample Images', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Normalize images
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# ====================================================
# === 2. BASIC CNN ARCHITECTURE ===
# ====================================================
"""
A basic CNN consists of:
- Convolutional layers for feature extraction
- Pooling layers for dimensionality reduction
- Fully connected layers for classification
"""

model_basic = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model_basic.compile(optimizer='adam',
                   loss='sparse_categorical_crossentropy',
                   metrics=['accuracy'])

print("\n=== Basic CNN Architecture ===")
model_basic.summary()

# Train for demonstration (reduced epochs)
history_basic = model_basic.fit(X_train, y_train, epochs=3, batch_size=64,
                                validation_split=0.2, verbose=1)

# ====================================================
# === 3. IMPROVED CNN WITH BATCH NORMALIZATION ===
# ====================================================
"""
Batch Normalization normalizes layer inputs, stabilizing training
and allowing higher learning rates.
"""

model_improved = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model_improved.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])

print("\n=== CNN with Batch Normalization ===")
model_improved.summary()

history_improved = model_improved.fit(X_train, y_train, epochs=3, batch_size=64,
                                      validation_split=0.2, verbose=1)

# ====================================================
# === 4. DATA AUGMENTATION ===
# ====================================================
"""
Data augmentation generates variations of training images,
effectively increasing the training set size and improving robustness.
"""

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Visualize augmented images
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
axes = axes.ravel()

img = X_train[0:1]  # Take one image
datagen.fit(X_train)

for i, batch in enumerate(datagen.flow(img, batch_size=1)):
    axes[i].imshow(batch[0])
    axes[i].axis('off')
    if i == 9:
        break

plt.suptitle('Data Augmentation Examples', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ====================================================
# === 5. CNN WITH DATA AUGMENTATION ===
# ====================================================
"""
Training with data augmentation prevents overfitting and improves
model generalization to new data.
"""

model_augmented = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model_augmented.compile(optimizer='adam',
                       loss='sparse_categorical_crossentropy',
                       metrics=['accuracy'])

history_augmented = model_augmented.fit(
    datagen.flow(X_train, y_train, batch_size=64),
    epochs=3,
    validation_data=(X_test, y_test),
    steps_per_epoch=len(X_train) // 64,
    verbose=1
)

# ====================================================
# === 6. TRAINING HISTORY VISUALIZATION ===
# ====================================================
"""
Plotting training and validation curves helps diagnose
overfitting and underfitting.
"""

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Plot 1: Accuracy
axes[0].plot(history_basic.history['accuracy'], label='Basic (Train)', linewidth=2)
axes[0].plot(history_basic.history['val_accuracy'], label='Basic (Val)', linewidth=2)
axes[0].plot(history_improved.history['accuracy'], label='Improved (Train)', linewidth=2)
axes[0].plot(history_improved.history['val_accuracy'], label='Improved (Val)', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Training Accuracy', fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Loss
axes[1].plot(history_basic.history['loss'], label='Basic (Train)', linewidth=2)
axes[1].plot(history_basic.history['val_loss'], label='Basic (Val)', linewidth=2)
axes[1].plot(history_improved.history['loss'], label='Improved (Train)', linewidth=2)
axes[1].plot(history_improved.history['val_loss'], label='Improved (Val)', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].set_title('Training Loss', fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ====================================================
# === 7. MODEL EVALUATION ===
# ====================================================
"""
Evaluate model performance on the test set and analyze
per-class performance.
"""

# Get predictions
y_pred = model_improved.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Overall accuracy
test_accuracy = np.mean(y_pred_classes == y_test.flatten())
print(f"\n=== Model Evaluation ===")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Per-class accuracy
from sklearn.metrics import confusion_matrix, classification_report

cm = confusion_matrix(y_test, y_pred_classes)

# Plot confusion matrix
plt.figure(figsize=(10, 8))
import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
           xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix', fontsize=12, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_classes, target_names=class_names))

# ====================================================
# === 8. LEARNING RATE SCHEDULING ===
# ====================================================
"""
Learning rate scheduling adjusts the learning rate during training,
helping escape local minima and fine-tune convergence.
"""

lr_schedule = keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=0.001,
    decay_steps=1000,
    decay_rate=0.96
)

optimizer_scheduled = keras.optimizers.Adam(learning_rate=lr_schedule)

model_scheduled = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model_scheduled.compile(optimizer=optimizer_scheduled,
                       loss='sparse_categorical_crossentropy',
                       metrics=['accuracy'])

print("\n=== Training with Learning Rate Scheduling ===")
history_scheduled = model_scheduled.fit(X_train, y_train, epochs=3, batch_size=64,
                                       validation_split=0.2, verbose=1)

# ====================================================
# === 9. TRANSFER LEARNING ===
# ====================================================
"""
Transfer learning uses pre-trained models (like VGG16, ResNet50)
trained on ImageNet to leverage learned features.
"""

# Load pre-trained VGG16
base_model = keras.applications.VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(32, 32, 3)
)

# Freeze base model weights
base_model.trainable = False

# Build transfer learning model
model_transfer = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model_transfer.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])

print("\n=== Transfer Learning Model ===")
print(f"Base model parameters: {base_model.count_params():,}")
print(f"Total model parameters: {model_transfer.count_params():,}")

# Train transfer learning model (just 1 epoch for demo)
history_transfer = model_transfer.fit(X_train, y_train, epochs=1, batch_size=64,
                                     validation_split=0.2, verbose=1)

# Evaluate transfer learning
test_loss_transfer, test_acc_transfer = model_transfer.evaluate(X_test, y_test)
print(f"Transfer Learning Test Accuracy: {test_acc_transfer:.4f}")

# ====================================================
# === 10. MODEL SAVING AND LOADING ===
# ====================================================
"""
Save trained models for deployment and inference.
"""

# Save model
model_improved.save('cifar10_cnn.h5')
print("\n✓ Model saved as 'cifar10_cnn.h5'")

# Load model
loaded_model = keras.models.load_model('cifar10_cnn.h5')
print("✓ Model loaded successfully")

# Test loaded model
test_loss, test_acc = loaded_model.evaluate(X_test, y_test, verbose=0)
print(f"Loaded Model Test Accuracy: {test_acc:.4f}")

print("\n✓ Convolutional Neural Networks Complete")
