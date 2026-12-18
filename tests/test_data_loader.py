"""Phase 1 loader contract and source-preservation checks."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import PROJECT_ROOT, load_retail_data


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Retail CSV not found"):
        load_retail_data(tmp_path / "absent.csv")


def test_missing_columns(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("InvoiceNo,Quantity\n001,2\n")
    with pytest.raises(ValueError, match="Missing required columns"):
        load_retail_data(path)


def test_identifier_preservation_and_no_cleaning(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text(
        "InvoiceNo,StockCode,Description,Quantity,InvoiceDate,UnitPrice,CustomerID,Country\n"
        "C001,001A,Café,-1,bad-date,0,001.0,France\n"
        "C001,001A,Café,-1,bad-date,0,001.0,France\n"
        "002,002B,,0,2023-01-01,-2,,France\n", encoding="utf-8-sig"
    )
    frame = load_retail_data(path)
    assert len(frame) == 3
    assert frame.loc[0, "InvoiceNo"] == "C001"
    assert frame.loc[0, "StockCode"] == "001A"
    assert frame.loc[0, "CustomerID"] == "001.0"
    assert frame.loc[0, "Description"] == "Café"
    assert frame.loc[0, "InvoiceDate"] == "bad-date"
    assert pd.isna(frame.loc[2, "CustomerID"])
    assert frame.duplicated().sum() == 1


def test_default_loader_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame = load_retail_data()
    assert frame.shape == (541909, 8)
    assert frame.CustomerID.nunique() == 4372


def test_original_files_unchanged():
    manifest = json.loads((PROJECT_ROOT / "reports/source_sha256.json").read_text())
    for name, expected in manifest.items():
        assert hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest() == expected
