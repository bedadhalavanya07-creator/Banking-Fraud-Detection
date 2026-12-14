
import pandas as pd
import os

print("BANKING FRAUD DETECTION PROJECT")
print("--------------------------------")

# Find project folder
base_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Find dataset
file_path = os.path.join(
    base_path, "dataset", "creditcard.csv"
)

print("Dataset path:", file_path)

# Check whether file exists
if not os.path.isfile(file_path):
    print("ERROR: Dataset file not found!")
else:
    data = pd.read_csv(file_path)

    print("\nDataset loaded successfully!")

    print("\nFirst 5 Transactions:")
    print(data.head())

    print("\nDataset Information:")
    data.info()

    print("\nDataset Shape:")
    print(data.shape)

    print("\nMissing Values:")
    print(data.isnull().sum())

    print("\nTransaction Counts:")
    print(data["Class"].value_counts())

import matplotlib.pyplot as plt
import seaborn as sns

#Count genuine and fraudulent transactions
print("\nTransaction Distribution:")
print(data["Class"].value_counts())

#Plot transaction distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="Class", data=data)
plt.title("Genuine vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.show()

#Transaction amount distribution
plt.figure(figsize=(8, 4))
sns.histplot(data["Amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.show()

print("\nEDA Completed Successfully!")

