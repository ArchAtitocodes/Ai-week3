# ===============================================
# Task 1: Classical ML with Scikit-learn
# Dataset: Iris Species Dataset
# Goal:
# 1. Preprocess data (handle missing values, encode labels)
# 2. Train a Decision Tree Classifier
# 3. Evaluate using accuracy, precision, and recall
# ===============================================

# Import required libraries
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

# -----------------------------------------------
# Step 1: Load the Iris dataset
# -----------------------------------------------
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)  # Feature data
y = pd.Series(iris.target)  # Target labels (numeric)

# Convert numeric labels to actual species names for readability
label_names = {i: name for i, name in enumerate(iris.target_names)}
y = y.map(label_names)

# Display first few rows
print("First five rows of the dataset:")
print(X.head())
print("\nSpecies labels:")
print(y.unique())

# -----------------------------------------------
# Step 2: Handle missing values (if any)
# -----------------------------------------------
# In Iris dataset there are no missing values, but we’ll demonstrate how to handle them:
X = X.fillna(X.mean())  # Replace missing values with column mean

# -----------------------------------------------
# Step 3: Encode labels (convert species names to numeric codes)
# -----------------------------------------------
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# -----------------------------------------------
# Step 4: Split the data into training and testing sets
# -----------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.3, random_state=42
)

# -----------------------------------------------
# Step 5: Train a Decision Tree Classifier
# -----------------------------------------------
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# -----------------------------------------------
# Step 6: Make predictions on the test set
# -----------------------------------------------
y_pred = clf.predict(X_test)

# -----------------------------------------------
# Step 7: Evaluate model performance
# -----------------------------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')

print("\n--- Evaluation Metrics ---")
print(f"Accuracy : {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall   : {recall:.2f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# -----------------------------------------------
# Step 8: (Optional) Visualize the decision tree
# -----------------------------------------------
import matplotlib.pyplot as plt
from sklearn import tree

plt.figure(figsize=(10, 6))
tree.plot_tree(clf, feature_names=iris.feature_names, class_names=iris.target_names, filled=True)
plt.title("Decision Tree for Iris Classification")
plt.show()
# End of Task 1.py