import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/raw/creditcard.csv")

# Create output folder
os.makedirs("reports/figures", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Transaction class distribution
plt.figure(figsize=(7, 5))

ax = sns.countplot(data=df, x="Class")

plt.yscale("log")
plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions (log scale)")

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f")

plt.savefig(
    "reports/figures/class_distribution.png",
    bbox_inches="tight"
)
plt.close()

# 2. Overall transaction amount distribution
plt.figure(figsize=(8, 5))

sns.histplot(x=np.log1p(df["Amount"]), bins=60)

plt.title("Transaction Amount Distribution (Log Transformed)")
plt.xlabel("Log(1 + Transaction Amount)")
plt.ylabel("Number of Transactions")

plt.savefig(
    "reports/figures/amount_distribution.png",
    bbox_inches="tight"
)
plt.close()

# 3. Fraudulent transaction amount distribution
fraud_df = df[df["Class"] == 1]

plt.figure(figsize=(8, 5))
sns.histplot(fraud_df["Amount"], bins=40)
plt.title("Fraudulent Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Number of Fraudulent Transactions")
plt.savefig("reports/figures/fraud_amount_distribution.png", bbox_inches="tight")
plt.close()

# 4. Transaction time distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Time"], bins=50)
plt.title("Transaction Time Distribution")
plt.xlabel("Time (seconds from the first transaction)")
plt.ylabel("Number of Transactions")
plt.savefig("reports/figures/time_distribution.png", bbox_inches="tight")
plt.close()

# 5. Feature correlation heatmap
plt.figure(figsize=(18, 14))
correlation = df.corr()
sns.heatmap(correlation, cmap="coolwarm", center=0, annot=False)
plt.title("Feature Correlation Heatmap")
plt.savefig("reports/figures/correlation_heatmap.png", bbox_inches="tight")
plt.close()

print("All five dataset visualizations generated successfully!")

print("\nSaved files:")
for file in os.listdir("reports/figures"):
    print(file)
