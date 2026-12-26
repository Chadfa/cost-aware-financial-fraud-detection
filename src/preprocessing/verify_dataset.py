
import os
import pandas as pd

# Dataset location
file_path = "dataset/raw/creditcard.csv"

# Check whether the file exists
if not os.path.exists(file_path):
    print("Dataset not found!")
else:
    print("Dataset found successfully!")

    # Load dataset
    df = pd.read_csv(file_path)

    print("\nDataset Information")
    print("-------------------")

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset information:")
    df.info()
