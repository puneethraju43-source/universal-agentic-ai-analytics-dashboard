
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = ROOT / "data" / "raw" / "sales_data.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "clean_sales_data.csv"

def clean_sales_data():

    df = pd.read_csv(INPUT_FILE)

    initial_rows = len(df)

    # Remove duplicate records
    df = df.drop_duplicates(subset=["order_id"])

    # Handle missing values
    df["region"] = df["region"].fillna("Unknown")
    df["product"] = df["product"].fillna("Unknown")
    df["quantity"] = df["quantity"].fillna(0)

    # Convert data types
    df["order_date"] = pd.to_datetime(
        df["order_date"], errors="coerce"
    )

    df["quantity"] = pd.to_numeric(
        df["quantity"], errors="coerce"
    )

    df["revenue"] = pd.to_numeric(
        df["revenue"], errors="coerce"
    )

    # Remove invalid business records
    df = df.dropna(subset=["order_id", "order_date"])
    df = df[df["quantity"] > 0]
    df = df[df["revenue"] >= 0]

    # Save cleaned dataset
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("DATA CLEANING COMPLETED")
    print(f"Initial records: {initial_rows}")
    print(f"Final records: {len(df)}")
    print(f"Removed records: {initial_rows - len(df)}")
    print(f"Saved file: {OUTPUT_FILE}")

if __name__ == "__main__":
    clean_sales_data()
