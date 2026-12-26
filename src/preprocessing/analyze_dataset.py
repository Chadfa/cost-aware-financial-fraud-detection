
import pandas as pd

# Load dataset
file_path = "dataset/raw/creditcard.csv"
df = pd.read_csv(file_path)

print("=" * 55)
print("FINANCIAL FRAUD DATASET - QUALITY ANALYSIS")
print("=" * 55)

# 1. Dataset dimensions
print("\n1. DATASET DIMENSIONS")
print("Total transactions:", df.shape[0])
print("Total columns:", df.shape[1])

# 2. Missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum().sum())
print("Total missing values")

# 3. Duplicate transactions
print("\n3. DUPLICATE ROWS")
print("Duplicate rows:", df.duplicated().sum())

# 4. Class distribution
print("\n4. CLASS DISTRIBUTION")
class_counts = df["Class"].value_counts().sort_index()

print("Legitimate transactions:", class_counts.get(0, 0))
print("Fraudulent transactions:", class_counts.get(1, 0))

print("\nClass percentages:")
print((df["Class"].value_counts(normalize=True) * 100).sort_index())

# 5. Transaction amount statistics
print("\n5. TRANSACTION AMOUNT STATISTICS")
print(df["Amount"].describe())

# 6. Transaction time statistics
print("\n6. TRANSACTION TIME STATISTICS")
print(df["Time"].describe())

# 7. Fraud transaction amount statistics
print("\n7. FRAUD TRANSACTION AMOUNTS")
fraud_df = df[df["Class"] == 1]

print(fraud_df["Amount"].describe())

print("\n" + "=" * 55)
print("DATASET QUALITY ANALYSIS COMPLETED")
print("=" * 55)
