"""Load the original retail data without cleaning or dropping records."""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = (
    "InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
    "UnitPrice", "CustomerID", "Country",
)
IDENTIFIER_DTYPES = {
    "InvoiceNo": "string", "StockCode": "string", "CustomerID": "string",
}


def load_retail_data(path: str | Path | None = None) -> pd.DataFrame:
    """Read the supplied UTF-8 CSV and validate its required columns.

    Relative paths resolve against the project root, independent of the current
    directory. By default, prefer data/raw/online_retail.csv, then the retained
    original at the root. Identifier values (including CustomerID's '.0' suffix)
    remain strings. Dates remain original strings for explicit quality checks.
    Missing values use pandas' default CSV missing-value interpretation.
    No rows are removed, corrected, or deduplicated.

    Raises:
        FileNotFoundError: If no dataset exists at the selected path.
        ValueError: If required columns are absent or UTF-8 decoding fails.
    """
    if path is None:
        raw_path = PROJECT_ROOT / "data" / "raw" / "online_retail.csv"
        csv_path = raw_path if raw_path.is_file() else PROJECT_ROOT / "online_retail.csv"
    else:
        csv_path = Path(path).expanduser()
        if not csv_path.is_absolute():
            csv_path = PROJECT_ROOT / csv_path
    if not csv_path.is_file():
        raise FileNotFoundError(f"Retail CSV not found: {csv_path}")
    try:
        frame = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=IDENTIFIER_DTYPES)
    except UnicodeDecodeError as exc:
        raise ValueError("Expected UTF-8 encoding, verified on the supplied CSV.") from exc
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
    return frame
