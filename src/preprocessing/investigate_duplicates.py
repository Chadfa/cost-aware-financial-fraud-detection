
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/raw/creditcard.csv")

# Find all rows that belong to duplicate groups
duplicate_mask = df.duplicated(keep=False)
duplicate_df = df[duplicate_mask]

# Find duplicate occurrences after the first copy
repeated_df = df[df.duplicated(keep="first")]

print("=" * 55)
print("DUPLICATE TRANSACTION INVESTIGATION")
print("=" * 55)

print("\n1. DUPLICATE SUMMARY")
print("All rows belonging to duplicate groups:", len(duplicate_df))
print("Repeated rows excluding first copies:", len(repeated_df))

print("\n2. DUPLICATE GROUPS BY CLASS")
print(duplicate_df["Class"].value_counts().sort_index())

print("\n3. REPEATED ROWS BY CLASS")
print(repeated_df["Class"].value_counts().sort_index())

print("\n4. DUPLICATE FRAUD RECORDS")
fraud_duplicates = duplicate_df[duplicate_df["Class"] == 1]
print("Fraud rows in duplicate groups:", len(fraud_duplicates))

print("\n5. EXAMPLE DUPLICATE RECORDS")
print(duplicate_df.head(10))

print("\n" + "=" * 55)
print("INVESTIGATION COMPLETED")
print("=" * 55)
