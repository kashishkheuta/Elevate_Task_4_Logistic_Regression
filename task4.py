
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    classification_report
)

print("All libraries imported successfully!")

# Load Breast Cancer Dataset

cancer = load_breast_cancer()

# Convert into DataFrame
df = pd.DataFrame(
    cancer.data,
    columns=cancer.feature_names
)

# Add target column
df["target"] = cancer.target

# Display first five rows
print("\nFIRST FIVE ROWS:")
print(df.head())

# Dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# Dataset information
print("\nDATASET INFORMATION:")
df.info()

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Display target classes
print("\nTARGET CLASSES:")
print(cancer.target_names)

# Save dataset
df.to_csv("breast_cancer.csv", index=False)

print("\nDataset saved successfully!")

# Separate Features and Target

X = df.drop("target", axis=1)
y = df["target"]

print("\nFEATURE SHAPE:")
print(X.shape)

print("\nTARGET SHAPE:")
print(y.shape)

print("\nTARGET DISTRIBUTION:")
print(y.value_counts())


# Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING AND TESTING DATA")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# Feature Standardization

scaler = StandardScaler()

# Fit scaler only on training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform testing data using training statistics
X_test_scaled = scaler.transform(X_test)

print("\nSTANDARDIZATION COMPLETED!")

print("Scaled Training Data Shape:", X_train_scaled.shape)
print("Scaled Testing Data Shape:", X_test_scaled.shape)

print("\nFirst 5 Scaled Values:")
print(X_train_scaled[:5])

# TRAIN LOGISTIC REGRESSION MODEL

model = LogisticRegression(max_iter=10000)

# Train the model
model.fit(X_train_scaled, y_train)

# Predict classes
y_pred = model.predict(X_test_scaled)

# Predict probabilities
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# Display results
print("\nLOGISTIC REGRESSION RESULTS")

print("First 10 Actual Values:")
print(y_test.head(10).values)

print("\nFirst 10 Predicted Values:")
print(y_pred[:10])

print("\nFirst 10 Predicted Probabilities:")
print(y_prob[:10])

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(accuracy)

print("Accuracy Percentage:", accuracy * 100)

# MODEL EVALUATION

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    classification_report
)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

# Precision
precision = precision_score(y_test, y_pred)

print("\nPRECISION:")
print(precision)

# Recall
recall = recall_score(y_test, y_pred)

print("\nRECALL:")
print(recall)

# Classification Report
print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Malignant", "Benign"]
))
# ROC-AUC SCORE

auc = roc_auc_score(y_test, y_prob)

print("\nROC-AUC SCORE:")
print(auc)

# ROC CURVE
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

import os
os.makedirs("plots", exist_ok=True)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr, tpr,
    label=f"Logistic Regression (AUC = {auc:.3f})"
)

plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("plots/roc_curve.png")
plt.show()
# CONFUSION MATRIX HEATMAP

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Malignant", "Benign"],
    yticklabels=["Malignant", "Benign"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix")

plt.tight_layout()
plt.savefig("plots/confusion_matrix.png")
plt.show()
# SIGMOID FUNCTION

z = np.linspace(-10, 10, 200)

sigmoid = 1 / (1 + np.exp(-z))

plt.figure(figsize=(7, 5))

plt.plot(z, sigmoid)

plt.axhline(0.5, linestyle="--")
plt.axvline(0, linestyle="--")

plt.xlabel("Input (z)")
plt.ylabel("Sigmoid Output / Probability")
plt.title("Sigmoid Function")

plt.grid(True)
plt.tight_layout()

plt.savefig("plots/sigmoid_curve.png")
plt.show()
# THRESHOLD TUNING

print("\nTHRESHOLD TUNING RESULTS")

for threshold in [0.3, 0.5, 0.7]:

    y_pred_threshold = (y_prob >= threshold).astype(int)

    precision = precision_score(y_test, y_pred_threshold)
    recall = recall_score(y_test, y_pred_threshold)

    malignant_recall = recall_score(
        y_test, y_pred_threshold, pos_label=0
    )

    print("\nThreshold:", threshold)
    print("Precision (Benign):", precision)
    print("Recall (Benign):", recall)
    print("Recall (Malignant):", malignant_recall)