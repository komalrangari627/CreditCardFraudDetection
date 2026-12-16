
import pandas as pd
import os

# Load original dataset
data = pd.read_csv("dataset/creditcard.csv")

# Create folder for test transactions
os.makedirs("test_transactions", exist_ok=True)

# Separate genuine and fraud transactions
genuine = data[data["Class"] == 0]
fraud = data[data["Class"] == 1]

# Select 5 transactions from each category
genuine_samples = genuine.sample(
    n=min(5, len(genuine)),
    random_state=42
)

fraud_samples = fraud.sample(
    n=min(5, len(fraud)),
    random_state=42
)

# Remove Class column before saving
genuine_samples = genuine_samples.drop(columns=["Class"])
fraud_samples = fraud_samples.drop(columns=["Class"])

# Save genuine transactions individually
for i in range(len(genuine_samples)):
    transaction = genuine_samples.iloc[[i]]

    filename = f"test_transactions/genuine_transaction_{i+1}.csv"

    transaction.to_csv(filename, index=False)

    print(f"Created: {filename} | Actual Label: Genuine")

# Save fraud transactions individually
for i in range(len(fraud_samples)):
    transaction = fraud_samples.iloc[[i]]

    filename = f"test_transactions/fraud_transaction_{i+1}.csv"

    transaction.to_csv(filename, index=False)

    print(f"Created: {filename} | Actual Label: Fraud")

print("\n================================")
print("TRANSACTION FILES CREATED!")
print("Genuine Transactions:", len(genuine_samples))
print("Fraud Transactions:", len(fraud_samples))
print("Total Transactions:", len(genuine_samples) + len(fraud_samples))
print("================================")
