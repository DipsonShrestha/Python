# Module 7: Real-World Projects - Project 6
# Image Classification using Pre-trained CNN

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, datasets
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 60)
print("PROJECT 6: IMAGE CLASSIFICATION")
print("=" * 60)

# ====================================================
# === 1. LOAD CIFAR-10 DATASET ===
# ====================================================
print("\n1. LOADING CIFAR-10 DATASET")
print("-" * 60)

(X_train, y_train), (X_test, y_test) = datasets.cifar10.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"Classes: {len(class_names)}")

# ====================================================
# === 2. VISUALIZE SAMPLE IMAGES ===
# ====================================================
print("\n2. VISUALIZING SAMPLE IMAGES")
print("-" * 60)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
axes = axes.ravel()

for i in range(10):
    axes[i].imshow(X_train[i])
    axes[i].set_title(class_names[y_train[i][0]])
    axes[i].axis('off')

plt.suptitle('CIFAR-10 Sample Images', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ====================================================
# === 3. BUILD CNN MODEL ===
# ====================================================
print("\n3. BUILDING CNN MODEL")
print("-" * 60)

model = keras.Sequential([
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

model.compile(optimizer='adam',
             loss='sparse_categorical_crossentropy',
             metrics=['accuracy'])

print(model.summary())

# ====================================================
# === 4. DATA AUGMENTATION ===
# ====================================================
print("\n4. DATA AUGMENTATION")
print("-" * 60)

datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

datagen.fit(X_train)
print("✓ Data augmentation configured")

# ====================================================
# === 5. TRAIN MODEL ===
# ====================================================
print("\n5. TRAINING MODEL")
print("-" * 60)

history = model.fit(
    datagen.flow(X_train, y_train, batch_size=64),
    epochs=5,
    validation_data=(X_test, y_test),
    steps_per_epoch=len(X_train) // 64,
    verbose=1
)

# ====================================================
# === 6. TRAINING HISTORY ===
# ====================================================
print("\n6. TRAINING HISTORY")
print("-" * 60)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history['accuracy'], label='Training Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Model Accuracy', fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'], label='Training Loss')
axes[1].plot(history.history['val_loss'], label='Validation Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].set_title('Model Loss', fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ====================================================
# === 7. MODEL EVALUATION ===
# ====================================================
print("\n7. MODEL EVALUATION")
print("-" * 60)

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# ====================================================
# === 8. PER-CLASS ACCURACY ===
# ====================================================
print("\n8. PER-CLASS ACCURACY")
print("-" * 60)

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

from sklearn.metrics import confusion_matrix, classification_report

cm = confusion_matrix(y_test, y_pred_classes)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_classes, target_names=class_names))

# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
           xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix', fontsize=12, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# ====================================================
# === 9. VISUALIZATION: PREDICTIONS ===
# ====================================================
print("\n9. VISUALIZING PREDICTIONS")
print("-" * 60)

fig, axes = plt.subplots(2, 5, figsize=(12, 6))
axes = axes.ravel()

test_indices = np.random.choice(len(X_test), 10, replace=False)

for i, idx in enumerate(test_indices):
    axes[i].imshow(X_test[idx])
    true_label = class_names[y_test[idx][0]]
    pred_label = class_names[y_pred_classes[idx]]
    color = 'green' if true_label == pred_label else 'red'
    axes[i].set_title(f'True: {true_label}\nPred: {pred_label}', color=color, fontweight='bold')
    axes[i].axis('off')

plt.suptitle('Sample Predictions', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ====================================================
# === 10. PROJECT SUMMARY ===
# ====================================================
print("\n10. PROJECT SUMMARY")
print("-" * 60)
print(f"✓ Dataset: CIFAR-10 with {len(X_train)} training images")
print(f"✓ Model: 3-layer CNN with batch normalization")
print(f"✓ Test Accuracy: {test_accuracy:.2%}")
print(f"✓ Successfully classified 10 different object categories")

print("\n" + "=" * 60)
print("PROJECT 6 COMPLETE")
print("=" * 60)
