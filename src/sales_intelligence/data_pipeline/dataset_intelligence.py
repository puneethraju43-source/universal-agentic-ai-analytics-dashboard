
import re


DOMAIN_KEYWORDS = {
    "Sales": [
        "sales", "revenue", "order", "unit_price",
        "discount", "sales_amount"
    ],
    "E-commerce": [
        "cart", "checkout", "shipping", "purchase",
        "buyer", "payment", "product"
    ],
    "Banking": [
        "account", "balance", "transaction",
        "loan", "interest", "credit", "debit"
    ],
    "Human Resources": [
        "employee", "salary", "department",
        "hire", "attendance", "performance"
    ],
    "Healthcare": [
        "patient", "diagnosis", "hospital",
        "doctor", "treatment", "appointment"
    ],
    "Education": [
        "student", "teacher", "course",
        "grade", "marks", "school", "attendance"
    ],
    "Inventory": [
        "stock", "warehouse", "inventory",
        "supplier", "reorder", "quantity"
    ],
    "Marketing": [
        "campaign", "click", "impression",
        "conversion", "advertising", "lead"
    ],
    "CRM": [
        "customer", "client", "contact",
        "opportunity", "pipeline"
    ],
}


COLUMN_ROLES = {
    "Date": ["date", "datetime", "timestamp", "created_at"],
    "Revenue / Amount": ["revenue", "amount", "sales_amount", "total_sales"],
    "Price": ["price", "unit_price", "selling_price"],
    "Quantity": ["quantity", "qty", "units", "stock"],
    "Product": ["product", "item", "sku"],
    "Customer": ["customer", "client", "buyer", "consumer"],
    "Transaction": ["order", "transaction", "invoice", "payment"],
    "Employee": ["employee", "staff", "worker"],
    "Department": ["department", "division", "team"],
    "Location": ["region", "city", "country", "location"],
    "Category": ["category", "segment", "type"],
    "Patient": ["patient"],
    "Student": ["student"],
    "Supplier": ["supplier", "vendor"],
}


def normalize_column(column):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(column).lower()
    ).strip("_")


def inspect_dataset(df):

    columns = [
        normalize_column(column)
        for column in df.columns
    ]

    detected_roles = {}

    for role, keywords in COLUMN_ROLES.items():

        matches = [
            original
            for original, normalized in zip(df.columns, columns)
            if any(
                keyword == normalized
                or keyword in normalized.split("_")
                for keyword in keywords
            )
        ]

        if matches:
            detected_roles[role] = matches

    domain_scores = {}

    for domain, keywords in DOMAIN_KEYWORDS.items():

        score = sum(
            1
            for column in columns
            for keyword in keywords
            if keyword == column or keyword in column.split("_")
        )

        if score:
            domain_scores[domain] = score

    if domain_scores:
        best_domain = max(
            domain_scores,
            key=domain_scores.get
        )
        classification_strength = domain_scores[best_domain]
    else:
        best_domain = "General"
        classification_strength = 0

    return {
        "dataset_domain": best_domain,
        "classification_strength": classification_strength,
        "detected_business_roles": detected_roles,
        "domain_scores": domain_scores,
        "total_records": len(df),
        "total_columns": len(df.columns),
    }
