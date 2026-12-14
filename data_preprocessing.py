
import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("BANKING FRAUD DETECTION")
print("-----------------------")

# Find dataset
base_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

file_path = os.path.join(
    base_path, "dataset", "creditcard.csv"
)

# Load dataset
data = pd.read_csv(file_path)

print("\nDataset loaded successfully!")

# Separate genuine and fraudulent transactions
print("\nTransaction Counts:")
print(data["Class"].value_counts())

# Separate input and output
X = data.drop("Class", axis=1)
y = data["Class"]

# Scale Amount and Time
scaler = StandardScaler()
X["Amount"] = scaler.fit_transform(X[["Amount"]])
X["Time"] = scaler.fit_transform(X[["Time"]])

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nData Preprocessing Completed!")

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("\nTraining Transactions:")
print(y_train.value_counts())

print("\nTesting Transactions:")
print(y_test.value_counts())
