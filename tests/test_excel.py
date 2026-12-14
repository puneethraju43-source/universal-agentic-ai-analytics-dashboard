import pandas as pd
import pytest

from src.sales_intelligence.data_pipeline.universal_processor import (
    process_dataset,
)


@pytest.mark.parametrize("extension", [".csv", ".xlsx"])
def test_process_dataset_supports_files(tmp_path, extension):

    data = pd.DataFrame({
        "Order Date": [
            "2026-01-01",
            "2026-01-02",
            "2026-01-01",
        ],
        "Region": ["South", "North", "South"],
        "Revenue": [1500, 2500, 1500],
    })

    file_path = tmp_path / f"sample{extension}"

    if extension == ".csv":
        data.to_csv(file_path, index=False)
    else:
        data.to_excel(file_path, index=False)

    df, summary, duplicates = process_dataset(file_path)

    assert len(df) == 2
    assert len(duplicates) == 1
    assert "order_date" in summary["datetime_columns"]
    assert pd.api.types.is_datetime64_any_dtype(df["order_date"])
    assert "revenue" in summary["numeric_columns"]


def test_rejects_unsupported_file_type(tmp_path):

    file_path = tmp_path / "sample.txt"
    file_path.write_text("sample data")

    with pytest.raises(ValueError):
        process_dataset(file_path)