
import pandas as pd
import numpy as np
from pathlib import Path

# Reproducible dataset
np.random.seed(42)

# Dataset configuration
records = 1000

products = {
    "Electronics": ["Laptop", "Mobile", "Headphones"],
    "Furniture": ["Chair", "Table", "Sofa"],
    "Clothing": ["Shirt", "Jeans", "Jacket"],
    "Accessories": ["Watch", "Bag", "Wallet"]
}

regions = ["North", "South", "East", "West"]
segments = ["Consumer", "Corporate", "Small Business"]
payments = ["Credit Card", "Debit Card", "UPI", "Cash"]

data = []

for i in range(records):
    category = np.random.choice(list(products.keys()))
    product = np.random.choice(products[category])

    quantity = np.random.randint(1, 10)
    unit_price = np.random.randint(300, 50000)
    discount = np.random.choice([0, 5, 10, 15, 20])

    revenue = round(
        quantity * unit_price * (1 - discount / 100), 2
    )

    data.append({
        "order_id": f"ORD-{i+1:05d}",
        "order_date": pd.Timestamp("2025-01-01")
        + pd.Timedelta(days=int(np.random.randint(0, 365))),
        "region": np.random.choice(regions),
        "category": category,
        "product": product,
        "quantity": quantity,
        "unit_price": unit_price,
        "discount": discount,
        "revenue": revenue,
        "customer_segment": np.random.choice(segments),
        "payment_method": np.random.choice(payments)
    })

df = pd.DataFrame(data)

# Save dataset in project directory
project_root = Path(__file__).resolve().parents[3]
output_path = project_root / "data" / "raw" / "sales_data.csv"

output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print("Sales dataset generated successfully!")
print(f"Total records: {len(df)}")
print(f"Saved to: {output_path}")
print(df.head())
