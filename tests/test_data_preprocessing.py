"""Small controlled unit fixtures plus a real-CSV integration check."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.data_loader import PROJECT_ROOT, REQUIRED_COLUMNS, load_retail_data
from src.data_preprocessing import (
    DataValidationError,
    analyze_outliers,
    clean_retail_data,
    load_cleaned_data,
    save_cleaned_data,
    standardize_data_types,
    validate_cleaned_data,
)


@pytest.fixture
def purchase():
    """One valid purchase with deliberately formatted identifiers/text."""
    return {
        "InvoiceNo": "0001", "StockCode": "001A", "Description": " Café mug ",
        "Quantity": 2, "InvoiceDate": "2023-01-01 09:00:00", "UnitPrice": 3.5,
        "CustomerID": "0017850.0", "Country": " France ",
    }


def make_frame(purchase, **changes):
    return pd.DataFrame([purchase, {**purchase, **changes}])


@pytest.mark.parametrize("customer", [None, pd.NA, np.nan, "", "  ", "\t"])
def test_missing_and_blank_customer_removal(purchase, customer):
    data, audit = clean_retail_data(make_frame(purchase, CustomerID=customer))
    assert len(data) == 1
    assert audit["mandatory_steps"][0]["rows_removed"] == 1
    assert not data.CustomerID.isna().any()


@pytest.mark.parametrize("invoice", ["C0002", " c0002 ", "C", "c"])
def test_cancelled_invoice_removal(purchase, invoice):
    data, audit = clean_retail_data(make_frame(purchase, InvoiceNo=invoice))
    assert len(data) == 1
    assert audit["mandatory_steps"][1]["rows_removed"] == 1


@pytest.mark.parametrize("quantity", [-5, 0, "-1", "0"])
def test_nonpositive_quantity_removal(purchase, quantity):
    data, audit = clean_retail_data(make_frame(purchase, Quantity=quantity))
    assert len(data) == 1
    assert audit["mandatory_steps"][2]["rows_removed"] == 1


@pytest.mark.parametrize("price", [-3.5, 0, "-0.01", "0"])
def test_nonpositive_price_removal(purchase, price):
    data, audit = clean_retail_data(make_frame(purchase, UnitPrice=price))
    assert len(data) == 1
    assert audit["mandatory_steps"][3]["rows_removed"] == 1


@pytest.mark.parametrize("date", ["not-a-date", "2023-02-30 09:00:00", None])
def test_invalid_dates_raise_with_count(purchase, date):
    with pytest.raises(DataValidationError) as caught:
        clean_retail_data(make_frame(purchase, InvoiceDate=date))
    assert caught.value.issues["InvoiceDate"]["invalid_or_missing_rows"] == 1


@pytest.mark.parametrize("column", ["Quantity", "UnitPrice"])
@pytest.mark.parametrize("value", ["bad", None, np.nan, np.inf, -np.inf, True])
def test_invalid_numeric_values_raise(purchase, column, value):
    with pytest.raises(DataValidationError) as caught:
        clean_retail_data(make_frame(purchase, **{column: value}))
    assert caught.value.issues[column]["invalid_rows"] == 1


@pytest.mark.parametrize(
    "quantity", [1.5, "2.1", "1.0000000000000001", 2**63, "9223372036854775808"]
)
def test_fractional_and_out_of_range_quantity_raise(purchase, quantity):
    with pytest.raises(DataValidationError) as caught:
        clean_retail_data(make_frame(purchase, Quantity=quantity))
    assert caught.value.issues["Quantity"]["invalid_rows"] == 1


def test_fail_before_dropping_conversion_error(purchase):
    # A later missing-ID removal must not conceal an unexpected numeric error.
    with pytest.raises(DataValidationError, match="Quantity"):
        clean_retail_data(make_frame(purchase, CustomerID=None, Quantity="bad"))


def test_identifier_preservation_and_customer_standardization(purchase):
    ids = ["17850.0", "001.00", "A001", "1.5", "001", "NA", "None", "nan"]
    frame = pd.DataFrame([{**purchase, "CustomerID": value} for value in ids])
    result, _ = clean_retail_data(frame)
    assert result.CustomerID.tolist() == [
        "17850", "001", "A001", "1.5", "001", "NA", "None", "nan"
    ]
    assert result.InvoiceNo.eq("0001").all()
    assert result.StockCode.eq("001A").all()
    assert result.Description.eq("Café mug").all()
    assert result.Country.eq("France").all()
    assert str(result.Quantity.dtype) == "int64"
    assert str(result.UnitPrice.dtype) == "float64"
    assert str(result.InvoiceDate.dtype) == "datetime64[ns]"


def test_actual_missing_identifiers_stay_missing(purchase):
    original = pd.DataFrame([
        {**purchase, "CustomerID": value} for value in [None, np.nan, pd.NA, " "]
    ])
    frame, _ = standardize_data_types(original)
    assert frame.CustomerID.isna().all()
    assert not frame.CustomerID.dropna().isin(["nan", "None", "<NA>"]).any()


def test_exact_duplicates_and_legitimate_repeated_lines(purchase):
    original = pd.DataFrame([
        purchase, purchase, {**purchase, "Quantity": 3},
        {**purchase, "UnitPrice": 4.0}, {**purchase, "Description": "Another label"},
    ])
    kept, audit = clean_retail_data(original)
    removed, optional = clean_retail_data(original, remove_exact_duplicates=True)
    assert len(kept) == 5
    assert len(removed) == 4
    assert audit["duplicates"]["exact_duplicates_beyond_first"] == 1
    assert audit["duplicates"]["groups_with_differing_quantity_or_price"] == 1
    assert audit["duplicates"]["impact_of_exact_removal"] == {
        "rows": 1, "purchase_value": 7.0, "customers": 0, "invoices": 0,
    }
    assert optional["optional_duplicate_removal"]["rows_removed"] == 1
    assert optional["row_reconciliation_passed"]


def test_whitespace_normalization_duplicate_audit(purchase):
    original = make_frame(purchase, Description="Café mug")
    _, audit = clean_retail_data(original)
    assert audit["input_exact_duplicates_beyond_first"] == 0
    assert audit["standardized_exact_duplicates_beyond_first"] == 1
    assert audit["duplicates"]["exact_duplicates_beyond_first"] == 1


def test_valid_extremes_and_candidate_cancellations_preserved(purchase):
    raw = pd.DataFrame([
        {**purchase, "Quantity": 80995},
        {**purchase, "InvoiceNo": "C0002", "Quantity": -80995,
         "InvoiceDate": "2023-01-01 09:30:00"},
    ])
    clean, _ = clean_retail_data(raw)
    report = analyze_outliers(clean, raw)
    assert clean.Quantity.tolist() == [80995]
    assert report["return_candidate_checks"][0]["candidate_return_rows"] == 1
    assert report["removed_rows"] == 0
    assert report["capped_rows"] == 0


def test_missing_descriptions_preserved_and_mapping_audited(purchase):
    original = pd.DataFrame([purchase, {**purchase, "Description": None},
                             {**purchase, "Description": " "}])
    cleaned, audit = clean_retail_data(original)
    assert len(cleaned) == 3
    report = audit["missing_descriptions"]
    assert report["missing_rows"] == 1
    assert report["blank_rows"] == 1
    assert report["affected_rows_with_one_candidate_description"] == 2
    assert report["imputed_rows"] == 0


def test_original_frame_preserved(purchase):
    original = make_frame(purchase, CustomerID=None)
    before = original.copy(deep=True)
    cleaned, _ = clean_retail_data(original)
    pd.testing.assert_frame_equal(original, before, check_exact=True)
    cleaned.loc[0, "Description"] = "Changed"
    pd.testing.assert_frame_equal(original, before, check_exact=True)


def test_empty_data(purchase):
    empty = pd.DataFrame([purchase]).iloc[:0]
    cleaned, audit = clean_retail_data(empty)
    assert cleaned.empty
    assert audit["total_rows_removed"] == 0
    assert audit["row_reconciliation_passed"]
    assert validate_cleaned_data(cleaned)["passed"]
    assert analyze_outliers(cleaned, empty)["removed_rows"] == 0


def test_all_rows_removed(purchase):
    cleaned, audit = clean_retail_data(pd.DataFrame([{**purchase, "CustomerID": None}]))
    assert cleaned.empty
    assert audit["total_rows_removed"] == 1
    assert audit["mandatory_steps"][1]["percent_removed_of_step_input"] == 0


def test_missing_required_columns(purchase):
    with pytest.raises(DataValidationError, match="StockCode"):
        clean_retail_data(pd.DataFrame([purchase]).drop(columns="StockCode"))


def test_extra_and_duplicate_columns_rejected(purchase):
    with pytest.raises(DataValidationError, match="unexpected_columns"):
        clean_retail_data(pd.DataFrame([{**purchase, "Unrecognized": 1}]))
    frame = pd.DataFrame([purchase])
    frame.columns = ["StockCode", *frame.columns[1:]]
    with pytest.raises(DataValidationError, match="duplicate_column_names"):
        clean_retail_data(frame)


def test_sequential_counts_do_not_double_count(purchase):
    original = pd.DataFrame([
        purchase,
        {**purchase, "CustomerID": None, "InvoiceNo": "C002", "Quantity": -1, "UnitPrice": 0},
        {**purchase, "InvoiceNo": "C003", "Quantity": -1, "UnitPrice": -2},
        {**purchase, "Quantity": 0, "UnitPrice": 0},
        {**purchase, "UnitPrice": 0},
    ])
    cleaned, audit = clean_retail_data(original)
    assert [s["rows_removed"] for s in audit["mandatory_steps"]] == [1, 1, 1, 1]
    assert [s["rows_remaining"] for s in audit["mandatory_steps"]] == [4, 3, 2, 1]
    assert [s["cumulative_rows_removed"] for s in audit["mandatory_steps"]] == [1, 2, 3, 4]
    assert len(original) == audit["total_rows_removed"] + len(cleaned)
    assert audit["mandatory_steps"][0]["percent_removed_of_step_input"] == 20


@pytest.mark.parametrize("deduplicate", [False, True])
def test_idempotency(purchase, deduplicate):
    first, _ = clean_retail_data(make_frame(purchase), remove_exact_duplicates=deduplicate)
    again, audit = clean_retail_data(first, remove_exact_duplicates=deduplicate)
    pd.testing.assert_frame_equal(first, again, check_exact=True)
    assert audit["total_rows_removed"] == 0


def test_csv_roundtrip_text_ids_and_float_precision(purchase, tmp_path):
    original = pd.DataFrame([
        {**purchase, "CustomerID": "NA", "Description": "None", "UnitPrice": 0.12345678901234566},
        {**purchase, "CustomerID": "001.0", "Description": None},
    ])
    cleaned, _ = clean_retail_data(original)
    path = tmp_path / "clean.csv"
    report = save_cleaned_data(cleaned, path)
    reloaded = load_cleaned_data(path)
    pd.testing.assert_frame_equal(cleaned, reloaded, check_exact=True)
    assert reloaded.loc[0, "CustomerID"] == "NA"
    assert reloaded.loc[0, "Description"] == "None"
    assert report["rows_saved"] == report["rows_reloaded"] == 2
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(REQUIRED_COLUMNS)


def test_empty_csv_roundtrip(purchase, tmp_path):
    empty, _ = clean_retail_data(pd.DataFrame([purchase]).iloc[:0])
    save_cleaned_data(empty, tmp_path / "empty.csv")
    pd.testing.assert_frame_equal(empty, load_cleaned_data(tmp_path / "empty.csv"))


def test_save_protects_original_source(purchase):
    clean, _ = clean_retail_data(pd.DataFrame([purchase]))
    with pytest.raises(ValueError, match="must not overwrite"):
        save_cleaned_data(clean, PROJECT_ROOT / "online_retail.csv")


def test_subseconds_not_silently_truncated(purchase, tmp_path):
    frame, _ = clean_retail_data(pd.DataFrame([purchase]))
    frame["InvoiceDate"] = pd.to_datetime(
        ["2023-01-01 09:00:00.001"], format="%Y-%m-%d %H:%M:%S.%f"
    )
    with pytest.raises(DataValidationError, match="Subsecond"):
        save_cleaned_data(frame, tmp_path / "subsecond.csv")


def test_real_dataset_integration(tmp_path):
    raw = load_retail_data()
    original_hashes = json.loads((PROJECT_ROOT / "reports/source_sha256.json").read_text())
    cleaned, audit = clean_retail_data(raw)
    assert [s["rows_remaining"] for s in audit["mandatory_steps"]] == [
        406829, 397924, 397924, 397884
    ]
    assert cleaned.shape == (397884, 8)
    assert cleaned.CustomerID.nunique() == 4338
    assert cleaned.InvoiceNo.nunique() == 18532
    assert audit["duplicates"]["exact_duplicates_beyond_first"] == 5192
    assert audit["duplicates"]["exact_deduplicated"]["rows"] == 392692
    assert validate_cleaned_data(cleaned)["passed"]
    assert audit["input_rows"] == audit["total_rows_removed"] + len(cleaned)
    optional, optional_audit = clean_retail_data(raw, remove_exact_duplicates=True)
    assert len(optional) == 392692
    assert not optional.duplicated(subset=list(REQUIRED_COLUMNS)).any()
    assert optional_audit["optional_duplicate_removal"]["rows_removed"] == 5192
    del optional
    again, _ = clean_retail_data(cleaned)
    pd.testing.assert_frame_equal(cleaned, again, check_exact=True)
    save_cleaned_data(cleaned, tmp_path / "real_cleaned.csv")
    pd.testing.assert_frame_equal(
        cleaned, load_cleaned_data(tmp_path / "real_cleaned.csv"), check_exact=True
    )
    for name, expected in original_hashes.items():
        assert hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest() == expected
