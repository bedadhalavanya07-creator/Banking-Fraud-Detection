
import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Get project folder path
base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load dataset
data = pd.read_csv(os.path.join(base_path, "dataset", "creditcard.csv"))

# Separate input and output
X = data.drop("Class", axis=1)
y = data["Class"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print("Training model...")
model.fit(X_train, y_train)

# Check accuracy
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model
os.makedirs(os.path.join(base_path, "models"), exist_ok=True)
joblib.dump(model, os.path.join(base_path, "models", "fraud_model.pkl"))

print("Model saved successfully!")
