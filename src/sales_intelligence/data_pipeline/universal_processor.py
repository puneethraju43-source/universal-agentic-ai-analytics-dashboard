
import pandas as pd
from pathlib import Path


# ============================================================
# 1. DATE DETECTION
# ============================================================

def detect_date_column(series, column_name):
    """
    Detect date columns using column names and actual values.
    Supports date values stored as text.
    """

    values = (
        series.dropna()
        .astype(str)
        .str.strip()
    )

    values = values[values != ""]

    if len(values) < 2:
        return False

    # Common date-related column names
    date_name_pattern = (
    r"(?:^|_)(?:date|datetime|time|timestamp|dob|birth|"
    r"created|updated|joined|hire|dt)(?:_|$)"
)

    name_hint = bool(
        pd.Series([column_name]).str.contains(
            date_name_pattern,
            case=False,
            regex=True
        ).iloc[0]
    )

    # Recognise common date formats
    date_pattern = (
    r"(?:\d{1,4}[-/\.]\d{1,2}[-/\.]\d{1,4})|"
    r"(?:\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})|"
    r"(?:[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4})"
)

    pattern_matches = values.str.contains(
        date_pattern,
        regex=True,
        na=False
    )

    pattern_ratio = pattern_matches.mean()

    # Avoid unnecessarily parsing ordinary text columns
    if not name_hint and pattern_ratio < 0.5:
        return False

    # Parse date values according to Pandas version
    try:
        pandas_major_version = int(
            pd.__version__.split(".")[0]
        )

        if pandas_major_version >= 2:

            parsed_dates = pd.to_datetime(
                values,
                errors="coerce",
                format="mixed"
            )

        else:

            parsed_dates = pd.to_datetime(
                values,
                errors="coerce",
                infer_datetime_format=True
            )

    except (TypeError, ValueError):

        parsed_dates = pd.to_datetime(
            values,
            errors="coerce"
        )

    valid_dates = parsed_dates.notna().sum()
    success_ratio = parsed_dates.notna().mean()

    # Require at least two valid dates and 80% success
    return (
        valid_dates >= 2
        and success_ratio >= 0.8
    )


# ============================================================
# 2. UNIVERSAL DATASET PROCESSOR
# ============================================================

def process_dataset(file):

    file_name = getattr(file, "name", str(file))
    extension = Path(file_name).suffix.lower()

    # --------------------------------------------------------
    # Read uploaded file
    # --------------------------------------------------------

    if hasattr(file, "seek"):
        file.seek(0)

    if extension in [".xlsx", ".xls"]:

        df = pd.read_excel(file)

    elif extension == ".csv":

        df = pd.read_csv(file)

    else:

        raise ValueError(
            "Only Excel and CSV files are supported."
        )

    if df.empty:

        raise ValueError(
            "The uploaded dataset is empty."
        )

    # --------------------------------------------------------
    # Standardize column names
    # --------------------------------------------------------

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(
            r"[^a-zA-Z0-9]+",
            "_",
            regex=True
        )
        .str.strip("_")
    )

    # Handle empty column names
    df.columns = [
        name if name else f"column_{i + 1}"
        for i, name in enumerate(df.columns)
    ]

    # Handle duplicate column names
    new_columns = []
    used_names = set()

    for original_name in df.columns:

        name = original_name
        counter = 1

        while name in used_names:

            counter += 1
            name = f"{original_name}_{counter}"

        new_columns.append(name)
        used_names.add(name)

    df.columns = new_columns

    # --------------------------------------------------------
    # Identify duplicate rows before removal
    # --------------------------------------------------------

    duplicate_rows = df[
        df.duplicated(keep="first")
    ].copy()

    # --------------------------------------------------------
    # Remove exact duplicates
    # --------------------------------------------------------

    duplicate_count = len(duplicate_rows)

    df = df.drop_duplicates().copy()

    # --------------------------------------------------------
    # Detect numeric columns
    # --------------------------------------------------------

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    # --------------------------------------------------------
    # Detect categorical columns
    # --------------------------------------------------------

    categorical_dtypes = ["object", "category", "bool"]

    if int(pd.__version__.split(".")[0]) >= 3:
        categorical_dtypes.append("str")

    categorical_columns = df.select_dtypes(
        include=categorical_dtypes
    ).columns.tolist()

    # --------------------------------------------------------
    # Detect existing datetime columns
    # --------------------------------------------------------

    datetime_columns = [
        column
        for column in df.columns
        if pd.api.types.is_datetime64_any_dtype(
            df[column]
        )
    ]

    # --------------------------------------------------------
    # Automatically detect dates stored as text
    # --------------------------------------------------------
    for column in categorical_columns.copy():

        if detect_date_column(df[column], column):

            parsed_dates = pd.to_datetime(
                df[column],
                errors="coerce",
                format="mixed"
            )

            if parsed_dates.notna().sum() >= 2:

                df[column] = parsed_dates
                datetime_columns.append(column)
                categorical_columns.remove(column)

    # --------------------------------------------------------
    # Missing-value analysis
    # --------------------------------------------------------

    missing_by_column = (
        df.isnull().sum().to_dict()
    )

    missing_percentage = (
        (df.isnull().mean() * 100)
        .round(2)
        .to_dict()
    )

    # --------------------------------------------------------
    # Dataset summary
    # --------------------------------------------------------

    summary = {

        "file_name": file_name,

        "total_rows": len(df),

        "total_columns": len(df.columns),

        "duplicates_removed": duplicate_count,

        "missing_values": int(
            df.isnull().sum().sum()
        ),

        "columns": df.columns.tolist(),

        "data_types": df.dtypes.astype(str).to_dict(),

        "numeric_columns": numeric_columns,

        "categorical_columns": categorical_columns,

        "datetime_columns": datetime_columns,

        "missing_by_column": missing_by_column,

        "missing_percentage": missing_percentage

    }

    # --------------------------------------------------------
    # Return processed dataset and summary
    # --------------------------------------------------------

    return df, summary, duplicate_rows
