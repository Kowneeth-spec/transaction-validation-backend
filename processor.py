"""
processor.py
============
Core CSV/XLSX processing pipeline.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from validators import (
    CUSTOMER_REQUIRED_COLUMNS,
    ORDER_REQUIRED_COLUMNS,
    PRODUCT_REQUIRED_COLUMNS,
    SCHEMA_COMBINED,
    SCHEMA_CUSTOMER,
    SCHEMA_ORDER,
    SCHEMA_PRODUCT,
    SCHEMA_TRANSACTION,
    TRANSACTION_REQUIRED_COLUMNS,
    detect_schema,
    first_present_col,
    get_column_value,
    get_required_columns,
    is_missing,
    normalize_columns,
    validate_all_present_fields,
    validate_amount,
    validate_date,
    validate_duplicate,
    validate_email,
    validate_order_status,
    validate_payment,
    validate_phone,
    validate_product_category,
    validate_quantity,
    validate_time,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLEANED_OUTPUT_FILENAME = "cleaned_output.csv"
ERROR_REPORT_FILENAME   = "error_report.csv"
ERROR_REPORT_COLUMNS    = ["Row Number", "Field Name", "Error Type", "Description"]
CHUNKS_FOLDER_NAME      = "chunks"
CHUNKS_ZIP_FILENAME     = "chunks.zip"
CHUNK_SIZE              = 1000
CSV_ENCODING            = "utf-8-sig"


# ---------------------------------------------------------------------------
# File reader
# ---------------------------------------------------------------------------

def read_file(file_path: Path) -> pd.DataFrame:
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        try:
            df = pd.read_csv(file_path, dtype=str, keep_default_na=False)
        except MemoryError:
            chunks = pd.read_csv(file_path, chunksize=50_000, dtype=str, keep_default_na=False)
            df = pd.concat(chunks, ignore_index=True)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(file_path, engine="openpyxl", dtype=str)
        df = df.fillna("")
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Upload CSV or XLSX.")

    if df.empty:
        raise ValueError("Uploaded file contains no records.")

    logger.info("[processor] Read %d rows x %d cols from %s", len(df), len(df.columns), file_path.name)
    return normalize_columns(df)


def read_csv_file(file_path: Path) -> pd.DataFrame:
    return read_file(file_path)


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------

def add_error(errors, row_index, field_name, error_type, description):
    errors.setdefault(int(row_index), []).append({
        "Row Number":  int(row_index) + 2,
        "Field Name":  field_name,
        "Error Type":  error_type,
        "Description": description,
    })


def add_messages(errors, row_index, field_name, error_type, messages):
    for msg in messages:
        add_error(errors, row_index, field_name, error_type, msg)


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------

def add_duplicate_errors(dataframe, errors, schema):
    schema_id_map = {
        SCHEMA_TRANSACTION: "transaction_id",
        SCHEMA_ORDER:       "order_id",
        SCHEMA_COMBINED:    "order_id",
        SCHEMA_PRODUCT:     "product_id",
        SCHEMA_CUSTOMER:    "customer_id",
    }
    preferred = schema_id_map.get(schema, "transaction_id")
    id_col = preferred if preferred in dataframe.columns else None

    if not id_col:
        for candidate in ("transaction_id", "order_id", "customer_id", "product_id"):
            if candidate in dataframe.columns:
                id_col = candidate
                break

    subset = [id_col] if id_col else None
    dup_messages = validate_duplicate(dataframe, subset=subset)
    for idx, msgs in dup_messages.items():
        for msg in msgs:
            add_error(errors, idx, id_col or "record", "Duplicate Record", msg)

    return len(dup_messages)


# ---------------------------------------------------------------------------
# Missing required values
# ---------------------------------------------------------------------------

def add_missing_value_errors(dataframe, errors, required_columns):
    existing = [c for c in required_columns if c in dataframe.columns]
    for idx, row in dataframe.iterrows():
        for col in existing:
            if is_missing(row[col]):
                add_error(errors, idx, col, "Missing Value", f"{col} is missing.")


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def build_error_report(errors):
    rows = [entry for idx in sorted(errors) for entry in errors[idx]]
    return pd.DataFrame(rows, columns=ERROR_REPORT_COLUMNS)


def split_valid_invalid(dataframe, errors):
    bad = set(errors.keys())
    valid_df   = dataframe.loc[~dataframe.index.isin(bad)].copy()
    invalid_df = dataframe.loc[ dataframe.index.isin(bad)].copy()
    return valid_df, invalid_df, bad


def calculate_statistics(total, valid, invalid, duplicates):
    actual_dups = min(duplicates, invalid)
    rate = round((valid / total) * 100, 2) if total else 0.0
    return {
        "total_records":     int(total),
        "valid_records":     int(valid),
        "invalid_records":   int(invalid),
        "duplicate_records": int(actual_dups),
        "validation_rate":   rate,
    }


# ---------------------------------------------------------------------------
# Chunk writer
# ---------------------------------------------------------------------------

def clear_chunk_outputs(chunks_folder, zip_path):
    chunks_folder.mkdir(parents=True, exist_ok=True)
    for f in chunks_folder.glob("chunk_*.csv"):
        f.unlink()
    if zip_path.exists():
        zip_path.unlink()


def create_chunk_outputs(dataframe, output_folder, chunk_size=CHUNK_SIZE, source_row_count=None):
    output_folder  = Path(output_folder)
    chunks_folder  = output_folder / CHUNKS_FOLDER_NAME
    zip_path       = output_folder / CHUNKS_ZIP_FILENAME
    chunk_paths: List[Path] = []

    output_folder.mkdir(parents=True, exist_ok=True)
    clear_chunk_outputs(chunks_folder, zip_path)

    if dataframe.empty:
        p = chunks_folder / "chunk_1.csv"
        dataframe.to_csv(p, index=False, encoding=CSV_ENCODING)
        chunk_paths.append(p)
    else:
        for num, start in enumerate(range(0, len(dataframe), chunk_size), 1):
            chunk = dataframe.iloc[start: start + chunk_size]
            p = chunks_folder / f"chunk_{num}.csv"
            chunk.to_csv(p, index=False, encoding=CSV_ENCODING)
            chunk_paths.append(p)

    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
        for cp in chunk_paths:
            zf.write(cp, arcname=cp.name)

    threshold = len(dataframe) if source_row_count is None else source_row_count
    return {
        "chunks_folder": str(chunks_folder),
        "chunks_zip":    str(zip_path),
        "chunk_files":   [p.name for p in chunk_paths],
        "chunk_count":   len(chunk_paths),
        "chunk_size":    chunk_size,
        "chunked":       threshold > chunk_size,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def process_csv_file(csv_file_path: Path, output_folder: Path) -> dict:
    t0 = time.monotonic()

    csv_file_path = Path(csv_file_path)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    dataframe  = read_file(csv_file_path)
    total_rows = len(dataframe)
    schema     = detect_schema(dataframe.columns.tolist())
    required   = get_required_columns(schema)

    logger.info("[processor] Schema: %s  Rows: %d  Cols: %s",
                schema, total_rows, list(dataframe.columns))

    errors: Dict[int, List[dict]] = {}

    dup_count = add_duplicate_errors(dataframe, errors, schema)
    add_missing_value_errors(dataframe, errors, required)
    validate_all_present_fields(dataframe, errors, add_error)

    valid_df, invalid_df, bad_indexes = split_valid_invalid(dataframe, errors)
    error_report = build_error_report(errors)

    valid_count   = len(valid_df)
    invalid_count = len(bad_indexes)

    cleaned_path = output_folder / CLEANED_OUTPUT_FILENAME
    invalid_path = output_folder / "invalid_records.csv"
    error_path   = output_folder / ERROR_REPORT_FILENAME

    valid_df.to_csv(cleaned_path, index=False, encoding=CSV_ENCODING)
    invalid_df.to_csv(invalid_path, index=False, encoding=CSV_ENCODING)
    error_report.to_csv(error_path, index=False, encoding=CSV_ENCODING)

    # Calculate missing values and rule violations counts
    missing_records_count = 0
    violation_records_count = 0
    for idx, err_list in errors.items():
        for err in err_list:
            etype = err.get("Error Type")
            if etype == "Missing Value":
                missing_records_count += 1
            elif etype != "Duplicate Record":
                violation_records_count += 1

    chunk_result = create_chunk_outputs(valid_df, output_folder, source_row_count=total_rows)

    elapsed = time.monotonic() - t0

    return {
        **calculate_statistics(total=total_rows, valid=valid_count,
                               invalid=invalid_count, duplicates=dup_count),
        "schema":                schema,
        "cleaned_output":        str(cleaned_path),
        "invalid_records_path":  str(invalid_path),
        "error_report":          str(error_path),
        "missing_records":       missing_records_count,
        "violation_records":     violation_records_count,
        "chunks_folder":         chunk_result["chunks_folder"],
        "chunks_zip":            chunk_result["chunks_zip"],
        "chunk_files":           chunk_result["chunk_files"],
        "chunk_count":           chunk_result["chunk_count"],
        "chunk_size":            chunk_result["chunk_size"],
        "chunked":               chunk_result["chunked"],
        "validation_duration_s": round(elapsed, 3),
    }


def process_transaction_file(csv_file_path, output_folder, original_filename=None):
    return process_csv_file(csv_file_path, output_folder)
