
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load dataset
DATA_PATH = os.path.join(BASE_DIR, "dataset", "creditcard.csv")

data = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")
print(data.head())

# Data preprocessing
print("\nMissing Values:")
print(data.isnull().sum().sum())

print("\nDuplicate Records:", data.duplicated().sum())

data = data.drop_duplicates()

# Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nData Splitting Completed!")

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTraining Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# Test model
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model
MODEL_PATH = os.path.join(
    BASE_DIR, "model", "fraud_model.pkl"
)

joblib.dump(model, MODEL_PATH)

print("\nModel Saved Successfully!")
print("Location:", MODEL_PATH)
