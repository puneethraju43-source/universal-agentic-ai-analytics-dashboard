
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

excel_file = ROOT / "data" / "raw" / "Swiggy Raw Data.xlsx"

df = pd.read_excel(excel_file)

print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

print("\n========== DATASET INFORMATION ==========\n")
print(df.info())

print("\n========== COLUMN NAMES ==========\n")
print(df.columns.tolist())

print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

print("\n========== DUPLICATES ==========\n")
print(df.duplicated().sum())

print("\n========== DATA TYPES ==========\n")
print(df.dtypes)

print("\n========== SAMPLE RECORDS ==========\n")
print(df.head(10))

print("\n========== DUPLICATE RECORDS ==========\n")
print(df[df.duplicated(keep=False)].head(10))