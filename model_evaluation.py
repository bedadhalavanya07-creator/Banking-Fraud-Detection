
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data = pd.read_csv(os.path.join(base_path, "dataset", "creditcard.csv"))

X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = joblib.load(os.path.join(base_path, "models", "fraud_model.pkl"))

predictions = model.predict(X_test)

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nActual Fraud Transactions:", (y_test == 1).sum())
print("Detected Fraud Transactions:", ((y_test == 1) & (predictions == 1)).sum())
