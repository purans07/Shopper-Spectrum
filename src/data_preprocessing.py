"""Auditable retail cleaning; no outlier removal or business feature engineering.

Run ``python -m src.data_preprocessing`` from the project root to regenerate the
selected CSV and structured audit. Exact duplicates are retained by default.
"""
from __future__ import annotations

import argparse
import hashlib
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_ns_dtype

from src.data_loader import PROJECT_ROOT, REQUIRED_COLUMNS, load_retail_data

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_OUTPUT = Path("data/processed/online_retail_cleaned.csv")


class DataValidationError(ValueError):
    """Unexpected input errors, with machine-readable counts and examples."""

    def __init__(self, issues: dict[str, Any]) -> None:
        self.issues = issues
        super().__init__("Data validation failed: " + json.dumps(issues, default=str))


def validate_input_data(data: pd.DataFrame) -> None:
    """Require the eight-field schema; reject extra/duplicate columns explicitly."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    extra = sorted(set(data.columns) - set(REQUIRED_COLUMNS))
    if missing or extra or data.columns.has_duplicates:
        raise DataValidationError({"missing_columns": missing,
                                   "unexpected_columns": extra,
                                   "duplicate_column_names": data.columns.has_duplicates})


def _blank(series: pd.Series) -> pd.Series:
    """True for actual missing values and empty/whitespace-only text."""
    return series.isna() | series.astype("string").str.strip().eq("").fillna(False)


def standardize_data_types(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Copy and standardize fields, raising on unexpected conversion problems.

    Only digit identifiers ending in .0 (or .00 etc.) lose that suffix; leading
    zeros and alphanumeric IDs remain intact. Missing values stay missing.
    Quantity must be finite, integral and fit signed int64. Price must be finite.
    Nonpositive numeric values are valid conversions and are filtered later.
    Dates must match the observed ISO format and be timezone-naive.
    Description and country whitespace is stripped without inventing values.
    """
    validate_input_data(data)
    frame = data.loc[:, list(REQUIRED_COLUMNS)].copy(deep=True)
    issues: dict[str, Any] = {}
    changes: dict[str, Any] = {}
    affected = pd.Series(False, index=frame.index)
    before = {column: str(dtype) for column, dtype in frame.dtypes.items()}
    for column in ("InvoiceNo", "StockCode", "Description", "CustomerID", "Country"):
        old = frame[column].astype("string")
        new = old.str.strip()
        whitespace = old.ne(new).fillna(False)
        suffixes = pd.Series(False, index=frame.index)
        if column == "CustomerID":
            suffixes = new.str.fullmatch(r"\d+\.0+", na=False)
            new = new.str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
            # pd.NA stays pd.NA; blanks become missing, never literal 'nan'.
            new = new.mask(new.eq(""), pd.NA)
        frame[column] = new
        changes[column] = {
            "whitespace_trimmed_rows": int(whitespace.sum()),
            "integral_suffix_normalized_rows": int(suffixes.sum()),
        }
        affected |= whitespace | suffixes
        if column in ("InvoiceNo", "StockCode") and _blank(new).any():
            issues[f"{column}_missing_or_blank"] = int(_blank(new).sum())

    for column in ("Quantity", "UnitPrice"):
        original = frame[column]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = numeric.isna() | ~np.isfinite(numeric)
        # Booleans are not purchase quantities or prices.
        invalid |= original.map(lambda value: isinstance(value, (bool, np.bool_)))
        fractional = pd.Series(False, index=frame.index)
        outside = pd.Series(False, index=frame.index)
        if column == "Quantity":
            fractional = (~invalid) & numeric.mod(1).ne(0)
            # Float int64's upper bound rounds to 2**63, which is out of range.
            if pd.api.types.is_float_dtype(numeric.dtype):
                outside = numeric.ge(2**63) | numeric.lt(-(2**63))
            else:
                outside = numeric.gt(np.iinfo(np.int64).max)
            # Decimal checks textual quantities before float parsing can round a
            # fractional string (for example "1.0000000000000001") to an integer.
            for position, value in enumerate(original):
                if isinstance(value, str):
                    try:
                        exact = Decimal(value.strip())
                        if exact.is_finite():
                            fractional.iloc[position] |= exact != exact.to_integral_value()
                            outside.iloc[position] |= (
                                exact < -(2**63) or exact > 2**63 - 1
                            )
                    except InvalidOperation:
                        pass  # Already counted as non-numeric by to_numeric.
            invalid |= fractional | outside
        if invalid.any():
            issues[column] = {
                "invalid_rows": int(invalid.sum()),
                "missing_or_non_numeric_rows": int(numeric.isna().sum()),
                "non_finite_rows": int((numeric.notna() & ~np.isfinite(numeric)).sum()),
                "fractional_rows": int(fractional.sum()),
                "out_of_int64_range_rows": int(outside.sum()),
                "examples": original.loc[invalid].head(5).astype("string").tolist(),
            }
        else:
            frame[column] = numeric.astype("int64" if column == "Quantity" else "float64")
        changes[column] = {
            "numeric_text_rows": int(
                original.map(lambda x: isinstance(x, str)).sum()
            )
        }

    dates = pd.to_datetime(frame.InvoiceDate, format=DATE_FORMAT, errors="coerce")
    bad_dates = dates.isna()
    if bad_dates.any():
        issues["InvoiceDate"] = {
            "invalid_or_missing_rows": int(bad_dates.sum()),
            "examples": frame.loc[bad_dates, "InvoiceDate"].head(5).astype("string").tolist(),
        }
    elif not is_datetime64_ns_dtype(dates.dtype) or getattr(dates.dt, "tz", None) is not None:
        issues["InvoiceDate"] = {"expected": "timezone-naive datetime64[ns]"}
    frame["InvoiceDate"] = dates
    changes["InvoiceDate"] = {"parsed_rows": int(dates.notna().sum())}
    if issues:
        raise DataValidationError(issues)
    after = {column: str(dtype) for column, dtype in frame.dtypes.items()}
    for column in REQUIRED_COLUMNS:
        if before[column] != after[column]:
            affected |= pd.Series(True, index=frame.index)
    return frame, {
        "rows_before": len(data), "rows_after": len(frame), "rows_removed": 0,
        "rows_with_value_or_dtype_changes": int(affected.sum()),
        "dtypes_before": before, "dtypes_after": after, "column_operations": changes,
        "unexpected_conversion_errors": {},
    }


def remove_missing_customer_ids(data: pd.DataFrame) -> pd.DataFrame:
    """Retain rows with a nonblank CustomerID; never alter the caller's frame."""
    return data.loc[~_blank(data.CustomerID)].copy()


def remove_cancelled_invoices(data: pd.DataFrame) -> pd.DataFrame:
    """Exclude C-prefixed invoices, ignoring surrounding space and letter case."""
    cancelled = (
        data.InvoiceNo.astype("string").str.strip().str.upper()
        .str.startswith("C", na=False)
    )
    return data.loc[~cancelled].copy()


def remove_invalid_quantities(data: pd.DataFrame) -> pd.DataFrame:
    """Retain strictly positive quantities after numeric validation."""
    return data.loc[data.Quantity.gt(0)].copy()


def remove_invalid_prices(data: pd.DataFrame) -> pd.DataFrame:
    """Retain strictly positive prices after numeric validation."""
    return data.loc[data.UnitPrice.gt(0)].copy()


def dataset_snapshot(data: pd.DataFrame) -> dict[str, Any]:
    """Small audit totals, not customer features or a net-revenue calculation."""
    return {
        "rows": len(data), "columns": len(data.columns),
        "customers": int(data.CustomerID.nunique()),
        "invoices": int(data.InvoiceNo.nunique()),
        "stockcodes": int(data.StockCode.nunique()),
        "descriptions": int(data.Description.nunique()),
        "countries": int(data.Country.nunique()),
        "purchase_value": round(float((data.Quantity * data.UnitPrice).sum()), 6),
    }


def _records(data: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert small representative samples to JSON-safe records."""
    return json.loads(data.to_json(orient="records", date_format="iso"))


def analyze_duplicates(data: pd.DataFrame) -> dict[str, Any]:
    """Compare exact eight-field deduplication with legitimate repeated items.

    The distinct-variant count distinguishes equal records from invoice/item
    repetitions with different quantity or price. Neither proves logging error.
    """
    duplicate = data.duplicated(subset=list(REQUIRED_COLUMNS), keep="first")
    members = data.duplicated(subset=list(REQUIRED_COLUMNS), keep=False)
    retained = dataset_snapshot(data)
    removed = dataset_snapshot(data.loc[~duplicate])
    groups = data.groupby(["InvoiceNo", "StockCode"], dropna=False, sort=False)
    group_sizes = groups.size()
    variants = groups[["Quantity", "UnitPrice"]].nunique()
    differing = group_sizes.gt(1) & variants.gt(1).any(axis=1)
    variant_keys = differing.loc[differing].head(5).index
    variant_examples = data.set_index(["InvoiceNo", "StockCode"])
    samples = (
        variant_examples.loc[variant_examples.index.isin(variant_keys)]
        .reset_index().head(15)
    )
    return {
        "scope": "All eight standardized original fields, after mandatory cleaning",
        "exact_duplicates_beyond_first": int(duplicate.sum()),
        "all_duplicate_group_rows": int(members.sum()),
        "repeated_invoice_stockcode_groups": int(group_sizes.gt(1).sum()),
        "groups_with_differing_quantity_or_price": int(differing.sum()),
        "duplicate_examples": _records(
            data.loc[members].sort_values(list(REQUIRED_COLUMNS), kind="stable").head(12)
        ),
        "differing_line_examples": _records(samples),
        "retained": retained, "exact_deduplicated": removed,
        "impact_of_exact_removal": {
            key: round(retained[key] - removed[key], 6)
            for key in ("rows", "purchase_value", "customers", "invoices")
        },
        "default_decision": "retain",
        "reason": (
            "Identical lines can be legitimate; the source has no unique "
            "line ID proving error."
        ),
    }


def investigate_descriptions(data: pd.DataFrame) -> dict[str, Any]:
    """Audit missing/blank descriptions and possible mappings; do not impute."""
    missing = data.Description.isna()
    blank = data.Description.astype("string").str.strip().eq("").fillna(False)
    valid = ~(missing | blank)
    mapping_counts = data.loc[valid].groupby("StockCode").Description.nunique()
    candidates = data.loc[missing | blank, "StockCode"].map(mapping_counts).fillna(0)
    return {
        "missing_rows": int(missing.sum()), "blank_rows": int(blank.sum()),
        "affected_rows": int((missing | blank).sum()),
        "affected_rows_with_one_candidate_description": int(candidates.eq(1).sum()),
        "affected_rows_with_ambiguous_descriptions": int(candidates.gt(1).sum()),
        "affected_rows_without_candidate_description": int(candidates.eq(0).sum()),
        "stockcodes_with_multiple_descriptions": int(mapping_counts.gt(1).sum()),
        "imputed_rows": 0, "removed_rows": 0,
        "policy": (
            "Preserve valid transactions. Review reliable StockCode mappings "
            "in the recommendation phase; never invent names."
        ),
    }


def analyze_outliers(
    data: pd.DataFrame, original: pd.DataFrame, top_n: int = 5,
) -> dict[str, Any]:
    """Audit extremes and candidate return matches, without removing/capping.

    Candidate matches use customer, StockCode, price and opposite quantity, with
    a cancellation/negative quantity at or after purchase time. The CSV lacks a
    return-to-purchase link, so candidates are not proven one-to-one matches.
    Equal opposite line values for the same customer are also shown as context,
    including different item codes; these do not prove a linked return.
    Only largest records (top_n per metric) are checked; this is not a full net
    returns reconciliation. The full original frame is required for candidates.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    raw, _ = standardize_data_types(original)
    metrics = pd.DataFrame({"Quantity": data.Quantity, "UnitPrice": data.UnitPrice,
                            "LineValue": data.Quantity * data.UnitPrice})
    if not np.isfinite(metrics.to_numpy()).all():
        raise DataValidationError({"LineValue": "Non-finite multiplication result"})
    percentiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]
    descriptive = json.loads(metrics.describe(percentiles=percentiles).to_json())
    iqr: dict[str, Any] = {}
    largest: dict[str, Any] = {}
    selected: list[int] = []
    # Positional indexing also works if the caller's DataFrame index is repeated.
    for column in metrics:
        values = metrics[column]
        q1, q3 = values.quantile([0.25, 0.75])
        width = q3 - q1
        low, high = q1 - 1.5 * width, q3 + 1.5 * width
        iqr[column] = {
            "q1": None if pd.isna(q1) else float(q1),
            "q3": None if pd.isna(q3) else float(q3),
            "lower_fence": None if pd.isna(low) else float(low),
            "upper_fence": None if pd.isna(high) else float(high),
            "flagged_rows": int((values.lt(low) | values.gt(high)).sum()),
        }
        positions = values.reset_index(drop=True).nlargest(top_n).index.tolist()
        selected.extend(positions)
        examples = data.iloc[positions].copy()
        examples["LineValue"] = metrics.iloc[positions].LineValue.to_numpy()
        largest[column] = _records(examples)
    cancellations = raw.InvoiceNo.str.upper().str.startswith("C", na=False)
    returns = raw.loc[cancellations | raw.Quantity.lt(0)]
    links = []
    for position in dict.fromkeys(selected):
        purchase = data.iloc[position]
        same_customer = returns.CustomerID.eq(purchase.CustomerID).fillna(False)
        mask = (same_customer & returns.StockCode.eq(purchase.StockCode)
                & returns.UnitPrice.eq(purchase.UnitPrice)
                & returns.Quantity.eq(-purchase.Quantity)
                & returns.InvoiceDate.ge(purchase.InvoiceDate))
        matches = returns.loc[mask]
        # Equal opposite value is context only: returns may use a Manual code.
        opposite_value = np.isclose(
            returns.Quantity * returns.UnitPrice,
            -(purchase.Quantity * purchase.UnitPrice), rtol=0, atol=0.005,
        )
        context = returns.loc[
            same_customer & opposite_value
            & returns.InvoiceDate.ge(purchase.InvoiceDate)
        ]
        links.append({
            "purchase": _records(data.iloc[[position]])[0],
            "candidate_return_rows": len(matches),
            "candidate_returns": _records(matches.head(5)),
            "same_customer_opposite_value_context_rows": len(context),
            "opposite_value_context": _records(context.head(5)),
        })
    return {"descriptive_statistics": descriptive, "iqr": iqr,
            "largest_records": largest, "return_candidate_checks": links,
            "removed_rows": 0, "capped_rows": 0,
            "measure": "gross positive purchase line value, not net revenue",
            "limitation": (
                "Cancellations are excluded but original purchases are not "
                "reversed. Candidate matching does not reconcile all returns "
                "or establish unique links."
            )}


def validate_cleaned_data(data: pd.DataFrame) -> dict[str, Any]:
    """Enforce selected-dataset rules; duplicates and missing descriptions allowed."""
    validate_input_data(data)
    issues = {}
    for column in ("InvoiceNo", "StockCode", "Description", "CustomerID", "Country"):
        if not isinstance(data[column].dtype, pd.StringDtype):
            issues[f"{column}_dtype"] = str(data[column].dtype)
        elif data[column].ne(data[column].str.strip()).fillna(False).any():
            issues[f"{column}_surrounding_whitespace"] = True
    for column in ("InvoiceNo", "StockCode", "CustomerID"):
        if _blank(data[column]).any():
            issues[f"{column}_missing_or_blank"] = int(_blank(data[column]).sum())
    if data.CustomerID.astype("string").str.fullmatch(r"\d+\.0+", na=False).any():
        issues["CustomerID_integral_suffix"] = True
    if data.InvoiceNo.astype("string").str.strip().str.upper().str.startswith("C", na=False).any():
        issues["cancelled_invoices"] = True
    if str(data.Quantity.dtype) != "int64":
        issues["Quantity_dtype"] = str(data.Quantity.dtype)
    if str(data.UnitPrice.dtype) != "float64":
        issues["UnitPrice_dtype"] = str(data.UnitPrice.dtype)
    for column in ("Quantity", "UnitPrice"):
        if not pd.api.types.is_numeric_dtype(data[column]):
            issues[f"{column}_not_numeric"] = True
        elif (
            data[column].isna().any()
            or not np.isfinite(data[column]).all()
            or data[column].le(0).any()
        ):
            issues[f"{column}_invalid_values"] = True
    if (str(data.InvoiceDate.dtype) != "datetime64[ns]"
            or data.InvoiceDate.isna().any()):
        issues["InvoiceDate_invalid_values_or_dtype"] = str(data.InvoiceDate.dtype)
    if issues:
        raise DataValidationError(issues)
    return {"passed": True, "rows": len(data), "columns": list(data.columns),
            "duplicates_allowed": True, "missing_descriptions_allowed": True}


def clean_retail_data(
    data: pd.DataFrame, *, remove_exact_duplicates: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return an independent cleaned frame and sequential, JSON-safe audit.

    Conversion validation runs first and fails loudly on malformed values, even
    on rows a later filter might remove. Four mandatory rules run in the stated
    order. Each removal is counted once. Optional eight-field deduplication is
    recorded separately. Row order is stable; the returned index is reset.
    """
    frame, types = standardize_data_types(data)
    input_duplicates = int(data.duplicated(subset=list(REQUIRED_COLUMNS)).sum())
    standardized_duplicates = int(frame.duplicated(subset=list(REQUIRED_COLUMNS)).sum())
    initial = len(frame)
    steps = []
    for name, operation in (
        ("remove_missing_customer_ids", remove_missing_customer_ids),
        ("remove_cancelled_invoices", remove_cancelled_invoices),
        ("remove_invalid_quantities", remove_invalid_quantities),
        ("remove_invalid_prices", remove_invalid_prices),
    ):
        before = len(frame)
        frame = operation(frame)
        removed = before - len(frame)
        steps.append({"operation": name, "rows_before": before,
                      "rows_removed": removed, "rows_remaining": len(frame),
                      "percent_removed_of_step_input": 100 * removed / before if before else 0.0,
                      "cumulative_rows_removed": initial - len(frame)})
    duplicates = analyze_duplicates(frame)
    descriptions = investigate_descriptions(frame)
    mandatory = dataset_snapshot(frame)
    optional_removed = 0
    if remove_exact_duplicates:
        before = len(frame)
        frame = frame.drop_duplicates(subset=list(REQUIRED_COLUMNS), keep="first")
        optional_removed = before - len(frame)
    frame = frame.reset_index(drop=True)
    validation = validate_cleaned_data(frame)
    removed_total = sum(step["rows_removed"] for step in steps) + optional_removed
    assert initial == removed_total + len(frame), "Row reconciliation failed"
    return frame, {
        "duplicate_policy": "remove_exact" if remove_exact_duplicates else "retain",
        "input_rows": initial, "input_exact_duplicates_beyond_first": input_duplicates,
        "standardized_exact_duplicates_beyond_first": standardized_duplicates,
        "standardization": types, "mandatory_steps": steps,
        "after_mandatory": mandatory, "duplicates": duplicates,
        "missing_descriptions": descriptions,
        "optional_duplicate_removal": {"enabled": remove_exact_duplicates,
                                       "rows_before": mandatory["rows"],
                                       "rows_removed": optional_removed,
                                       "rows_remaining": len(frame)},
        "total_rows_removed": removed_total, "selected": dataset_snapshot(frame),
        "row_reconciliation_passed": initial == removed_total + len(frame),
        "validation": validation,
    }


def _project_path(path: str | Path) -> Path:
    target = Path(path).expanduser()
    return target if target.is_absolute() else PROJECT_ROOT / target


def load_cleaned_data(path: str | Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    """Reload UTF-8 output with explicit identifiers, dates and numeric types.

    keep_default_na=False protects valid literal text such as 'NA' or 'None'.
    Only empty fields are interpreted as missing; validation then applies.
    """
    source = _project_path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Cleaned retail CSV not found: {source}")
    frame = pd.read_csv(
        source, encoding="utf-8", keep_default_na=False, na_values=[""],
        dtype={"InvoiceNo": "string", "StockCode": "string", "Description": "string",
               "CustomerID": "string", "Country": "string", "Quantity": "int64",
               "UnitPrice": "float64"}, float_precision="round_trip",
    )
    validate_input_data(frame)
    frame["InvoiceDate"] = pd.to_datetime(frame.InvoiceDate, format=DATE_FORMAT, errors="raise")
    validate_cleaned_data(frame)
    return frame


def save_cleaned_data(
    data: pd.DataFrame, path: str | Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    """Validate, save eight fields without index, reload and compare every value.

    Default output is ignored by Git. Never overwrite the retained source CSV,
    its data/raw alternate, or any path outside data/processed within the project.
    External test/output paths are allowed, except protected source paths.
    """
    validate_cleaned_data(data)
    target = _project_path(path).resolve()
    protected = {(PROJECT_ROOT / "online_retail.csv").resolve(),
                 (PROJECT_ROOT / "data/raw/online_retail.csv").resolve(),
                 (PROJECT_ROOT / "Project Title.docx").resolve()}
    if target in protected or (PROJECT_ROOT in target.parents
                               and (PROJECT_ROOT / "data/processed") not in target.parents):
        raise ValueError("Output must not overwrite source/project files; use data/processed/.")
    # The fixed CSV timestamp format must not silently truncate subsecond data.
    if data.InvoiceDate.ne(data.InvoiceDate.dt.floor("s")).any():
        raise DataValidationError({
            "InvoiceDate": (
                "Subsecond values cannot be saved with the seconds-only "
                "CSV contract"
            )
        })
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = data.reset_index(drop=True).copy()
    # CSV has one empty-field representation for blank and missing text.
    for column in ("Description", "Country"):
        expected[column] = expected[column].mask(expected[column].eq(""), pd.NA)
    # Re-executing the earlier notebook phase must not rewrite identical data.
    unchanged = False
    if target.is_file():
        try:
            pd.testing.assert_frame_equal(
                expected, load_cleaned_data(target), check_exact=True
            )
            unchanged = True
        except (AssertionError, ValueError):
            pass
    if not unchanged:
        data.to_csv(target, index=False, encoding="utf-8", date_format=DATE_FORMAT)
    reloaded = load_cleaned_data(target)
    pd.testing.assert_frame_equal(expected, reloaded, check_exact=True)
    output_path = (
        str(target.relative_to(PROJECT_ROOT))
        if PROJECT_ROOT in target.parents else str(target)
    )
    return {"path": output_path,
            "rows_saved": len(data), "rows_reloaded": len(reloaded),
            "full_value_dtype_comparison_passed": True,
            "csv_empty_text_policy": (
                "Empty Description/Country fields reload as missing; "
                "no invented text."
            ),
            "encoding": "utf-8", "date_format": DATE_FORMAT,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}


def main() -> None:
    """Regenerate Phase 2 artifacts and verify raw-file integrity/idempotency."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remove-exact-duplicates", action="store_true",
                        help="Opt in to exact eight-field removal (default: retain)")
    args = parser.parse_args()
    hashes = json.loads((PROJECT_ROOT / "reports/source_sha256.json").read_text())
    for name, expected in hashes.items():
        if hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest() != expected:
            raise DataValidationError({"source_hash_mismatch": name})
    original = load_retail_data()
    cleaned, audit = clean_retail_data(
        original, remove_exact_duplicates=args.remove_exact_duplicates
    )
    audit["outliers"] = analyze_outliers(cleaned, original)
    again, _ = clean_retail_data(cleaned, remove_exact_duplicates=args.remove_exact_duplicates)
    pd.testing.assert_frame_equal(cleaned, again, check_exact=True)
    audit["idempotency_passed"] = True
    audit["source_hashes_passed"] = True
    # An optional policy run gets a report only; it cannot replace the selected CSV.
    if args.remove_exact_duplicates:
        report_path = PROJECT_ROOT / "reports/cleaning_summary_optional_deduplicated.json"
    else:
        audit["saved_dataset"] = save_cleaned_data(cleaned)
        report_path = PROJECT_ROOT / "reports/cleaning_summary.json"
    for name, expected in hashes.items():
        assert hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest() == expected
    report_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(pd.DataFrame(audit["mandatory_steps"]).to_string(index=False))
    print("Selected:", audit["selected"])
    print("Audit:", report_path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
