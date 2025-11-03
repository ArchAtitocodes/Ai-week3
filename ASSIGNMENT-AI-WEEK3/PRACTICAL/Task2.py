# =====================================================
# Task 2: Deep Learning with TensorFlow
# Dataset: MNIST Handwritten Digits
# Goal:
# 1. Build a CNN model to classify handwritten digits.
# 2. Achieve >95% test accuracy.
# 3. Visualize model predictions on 5 sample images.
# =====================================================

# Import required libraries
import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------
# Step 1: Load and preprocess the MNIST dataset
# ---------------------------------------------
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

# Normalize pixel values (0–255) to (0–1)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Reshape images to include channel dimension (28x28x1)
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

print(f"Training data shape: {x_train.shape}")
print(f"Test data shape: {x_test.shape}")

# ---------------------------------------------
# Step 2: Build the CNN model
# ---------------------------------------------
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),  # prevent overfitting
    layers.Dense(10, activation='softmax')  # 10 output classes (digits 0–9)
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Display model summary
model.summary()

# ---------------------------------------------
# Step 3: Train the model
# ---------------------------------------------
history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=2
)

# ---------------------------------------------
# Step 4: Evaluate model performance on test set
# ---------------------------------------------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {test_acc * 100:.2f}%")

# Ensure it meets the goal (>95%)
if test_acc >= 0.95:
    print("🎯 Goal achieved: Accuracy > 95%")
else:
    print("⚠️ Model accuracy below 95% — try increasing epochs or tuning model.")

# ---------------------------------------------
# Step 5: Visualize predictions on 5 sample images
# ---------------------------------------------
predictions = model.predict(x_test[:5])

plt.figure(figsize=(10, 3))
for i in range(5):
    plt.subplot(1, 5, i+1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    pred_label = np.argmax(predictions[i])
    true_label = y_test[i]
    color = 'green' if pred_label == true_label else 'red'
    plt.title(f"Pred: {pred_label}\nTrue: {true_label}", color=color)
    plt.axis('off')

plt.suptitle("Model Predictions on 5 Sample Images")
plt.show()

# End of Task 2.py