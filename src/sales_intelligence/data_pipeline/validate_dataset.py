
import pandas as pd
from pathlib import Path

# Locate dataset
ROOT = Path(__file__).resolve().parents[3]
FILE = ROOT / "data" / "raw" / "sales_data.csv"

# Load dataset
df = pd.read_csv(FILE)

print("\n===== SALES DATA QUALITY REPORT =====")

# 1. Dataset dimensions
print("\nDataset shape:", df.shape)

# 2. Missing values
print("\nMissing values:")
print(df.isnull().sum())

# 3. Duplicate records
print("\nDuplicate records:", df.duplicated().sum())

# 4. Data types
print("\nColumn data types:")
print(df.dtypes)

# 5. Revenue statistics
print("\nRevenue statistics:")
print(df["revenue"].describe())

print("\n===== VALIDATION COMPLETED =====")
