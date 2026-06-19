import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import quote
from uuid import uuid4

import pandas as pd
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename

from processor import (
    CSV_ENCODING,
    CLEANED_OUTPUT_FILENAME,
    CHUNKS_FOLDER_NAME,
    CHUNKS_ZIP_FILENAME,
    ERROR_REPORT_FILENAME,
    process_csv_file,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
OUTPUT_FOLDER = BASE_DIR / "outputs"

# Single shared pointer files (metadata only – no results stored here)
LATEST_UPLOAD_FILE = UPLOAD_FOLDER / ".latest_upload"
LATEST_UPLOAD_METADATA_FILE = UPLOAD_FOLDER / ".latest_upload.json"

# The active summary is written to a session sub-folder; this pointer tracks
# the path of the *current* session summary so download endpoints can find it.
CURRENT_SUMMARY_POINTER = OUTPUT_FOLDER / ".current_summary.json"

CSV_MIMETYPE = "text/csv; charset=utf-8"
MIMETYPES_BY_EXTENSION = {
    ".csv": CSV_MIMETYPE,
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
    ".json": "application/json; charset=utf-8",
    ".zip": "application/zip",
}

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
INTERNAL_UPLOAD_RE = re.compile(r"^(?P<stem>.+)-\d{14}-[0-9a-f]{8}(?P<suffix>\.[^.]+)$")

# ---------------------------------------------------------------------------
# Error explanation mappings  (POST /explain-error)
# ---------------------------------------------------------------------------
ERROR_EXPLANATIONS: dict[str, str] = {
    "invalid phone number": "Phone number length does not match the configured country rule.",
    "invalid phone": "Phone number length does not match the configured country rule.",
    "invalid date": "The date provided is not in the expected format or falls outside the allowed range.",
    "invalid payment mode": "The payment method specified is not supported. Accepted modes: Cash, Card, UPI, Net Banking.",
    "missing value": "A required field is empty or was not provided in the request.",
    "duplicate record": "A record with the same unique identifier already exists in the system.",
    "invalid amount": "The amount entered is either negative, exceeds the allowed limit, or contains an invalid format.",
    "invalid email": "The email address is not in a valid address format.",
    "invalid email address": "The email address is not in a valid address format.",
}

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1 GB
CORS(
    app,
    expose_headers=["Content-Disposition", "Content-Type", "Content-Length"],
)


# ---------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------

def ensure_storage_folders() -> None:
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_mimetype_for_path(path: Path) -> str:
    return MIMETYPES_BY_EXTENSION.get(path.suffix.lower(), "application/octet-stream")


def sanitize_download_name(filename: Optional[str], fallback: str) -> str:
    safe_name = secure_filename(filename or "")
    fallback_name = secure_filename(fallback or "download.csv")

    if not fallback_name:
        fallback_name = "download.csv"
    if not safe_name:
        safe_name = fallback_name
    if not Path(safe_name).suffix:
        fallback_suffix = Path(fallback_name).suffix or ".csv"
        safe_name = f"{Path(safe_name).stem or 'download'}{fallback_suffix}"

    return safe_name


def content_disposition(download_name: str) -> str:
    quoted_name = quote(download_name)
    return f'attachment; filename="{download_name}"; filename*=UTF-8\'\'{quoted_name}'


def user_facing_original_name(saved_filename: str, original_filename: Optional[str] = None) -> str:
    suffix = Path(saved_filename).suffix.lower() or ".csv"
    fallback = f"original_transactions{suffix}"
    safe_original = sanitize_download_name(original_filename, fallback)
    if INTERNAL_UPLOAD_RE.match(safe_original):
        return fallback
    return safe_original


# ---------------------------------------------------------------------------
# Upload metadata helpers
# ---------------------------------------------------------------------------

def read_latest_upload_metadata() -> dict:
    if LATEST_UPLOAD_METADATA_FILE.exists():
        try:
            data = json.loads(LATEST_UPLOAD_METADATA_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("saved_filename"):
                return data
        except json.JSONDecodeError:
            logger.warning("Latest upload metadata is invalid JSON; falling back to pointer file.")

    if LATEST_UPLOAD_FILE.exists():
        latest_name = LATEST_UPLOAD_FILE.read_text(encoding="utf-8").strip()
        if latest_name:
            return {"saved_filename": latest_name}

    return {}


def get_latest_upload_record() -> Tuple[Path, str]:
    metadata = read_latest_upload_metadata()
    saved_filename = secure_filename(metadata.get("saved_filename", ""))

    if not saved_filename:
        raise FileNotFoundError("No uploaded file found. Please upload a CSV or XLSX file first.")

    upload_path = UPLOAD_FOLDER / saved_filename
    if not upload_path.is_file():
        raise FileNotFoundError("The last uploaded file is no longer available.")

    original_name = user_facing_original_name(
        saved_filename,
        metadata.get("original_filename"),
    )
    return upload_path, original_name


def original_filename_for_upload(upload_path: Path) -> str:
    metadata = read_latest_upload_metadata()
    if metadata.get("saved_filename") == upload_path.name:
        return user_facing_original_name(upload_path.name, metadata.get("original_filename"))
    return user_facing_original_name(upload_path.name)


def is_allowed_csv(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def save_uploaded_csv(file_storage) -> Path:
    ensure_storage_folders()

    original_name = secure_filename(file_storage.filename or "transactions.csv")
    suffix = Path(original_name).suffix.lower() or ".csv"
    uploaded_at = datetime.now(timezone.utc)
    timestamp = uploaded_at.strftime("%Y%m%d%H%M%S")
    saved_name = f"{Path(original_name).stem}-{timestamp}-{uuid4().hex[:8]}{suffix}"
    saved_path = UPLOAD_FOLDER / saved_name

    file_storage.save(saved_path)
    LATEST_UPLOAD_FILE.write_text(saved_name, encoding="utf-8")
    LATEST_UPLOAD_METADATA_FILE.write_text(
        json.dumps(
            {
                "saved_filename": saved_name,
                "original_filename": original_name,
                "uploaded_at": uploaded_at.isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info("[upload] Saved: %s  (original: %s)", saved_name, original_name)
    return saved_path


def get_requested_filename() -> Optional[str]:
    if request.form.get("filename"):
        return request.form["filename"]
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        return payload.get("filename")
    return None


def get_upload_path() -> Path:
    """
    Resolve the upload file for THIS request.

    IMPORTANT: Only a filename explicitly provided in the POST body is accepted.
    The old glob-fallback (which picked up stale uploads and caused the "999 rows"
    bug) has been intentionally removed.  If no filename is provided, callers must
    use the /upload-and-validate combined endpoint instead.
    """
    requested_filename = get_requested_filename()

    if not requested_filename:
        raise FileNotFoundError(
            "No filename provided. Use /upload-and-validate to upload and validate "
            "in one step, or supply a 'filename' field in the request body."
        )

    safe_name = secure_filename(requested_filename)
    requested_path = UPLOAD_FOLDER / safe_name
    logger.info("[get_upload_path] Requested file: %s", requested_path)

    if not requested_path.exists():
        raise FileNotFoundError(
            f"Uploaded file '{safe_name}' not found on server. "
            "Please re-upload the file."
        )

    logger.info("[get_upload_path] Resolved: %s", requested_path)
    return requested_path


# ---------------------------------------------------------------------------
# Session summary helpers
# ---------------------------------------------------------------------------

def read_current_summary() -> Optional[dict]:
    """Read the summary for the most recently completed validation session."""
    if not CURRENT_SUMMARY_POINTER.exists():
        return None
    try:
        pointer = json.loads(CURRENT_SUMMARY_POINTER.read_text(encoding="utf-8"))
        summary_path = Path(pointer.get("summary_path", ""))
        if summary_path.is_file():
            return json.loads(summary_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, KeyError):
        pass
    return None


def write_current_summary_pointer(summary_path: Path) -> None:
    """Update the pointer so /summary and download endpoints find the latest run."""
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    CURRENT_SUMMARY_POINTER.write_text(
        json.dumps({"summary_path": str(summary_path)}, indent=2),
        encoding="utf-8",
    )


def get_current_session_files() -> dict:
    """Return the file paths stored in the current session summary."""
    summary = read_current_summary()
    if not summary:
        return {}
    return summary.get("session_files", {})


# ---------------------------------------------------------------------------
# Validation report (written inside session folder)
# ---------------------------------------------------------------------------

def write_validation_report(summary: dict, session_folder: Path) -> Path:
    report_rows = [
        {"Metric": "Session ID",        "Value": summary.get("session_id", "")},
        {"Metric": "Generated At",      "Value": summary.get("generated_at", "")},
        {"Metric": "Source File",       "Value": summary.get("original_filename", "")},
        {"Metric": "Schema",            "Value": summary.get("schema", "")},
        {"Metric": "Total Records",     "Value": summary.get("total_records", 0)},
        {"Metric": "Valid Records",     "Value": summary.get("valid_records", 0)},
        {"Metric": "Invalid Records",   "Value": summary.get("invalid_records", 0)},
        {"Metric": "Duplicate Records", "Value": summary.get("duplicate_records", 0)},
        {"Metric": "Missing Values",    "Value": summary.get("missing_records", 0)},
        {"Metric": "Rule Violations",   "Value": summary.get("violation_records", 0)},
        {"Metric": "Validation Rate",   "Value": f"{summary.get('validation_rate', 0)}%"},
        {"Metric": "Duration (s)",      "Value": summary.get("validation_duration_s", "")},
    ]
    report_path = session_folder / "validation_report.xlsx"
    pd.DataFrame(report_rows).to_excel(report_path, index=False, engine="openpyxl")
    logger.info("[run_validations] Validation report: %s", report_path)
    return report_path


# ---------------------------------------------------------------------------
# Core validation orchestrator – completely session-scoped
# ---------------------------------------------------------------------------

def run_validations(upload_path: Path) -> dict:
    """
    Execute the full validation pipeline for upload_path.

    Every run gets its own session_id and writes outputs into:
        outputs/<session_id>/

    Returns the complete summary dict (with session_id and all file paths).
    No shared/global mutable state is used.
    """
    ensure_storage_folders()

    # --- Create a fresh session directory for this run ---
    session_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    session_folder = OUTPUT_FOLDER / session_id
    session_folder.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("[run_validations] SESSION START : %s", session_id)
    logger.info("[run_validations] Input file    : %s", upload_path.name)
    print(f"[run_validations] Session ID   : {session_id}")
    print(f"[run_validations] Input file   : {upload_path.name}")
    print(f"[run_validations] Output dir   : {session_folder}")

    # --- Run the processor (all I/O goes to session_folder) ---
    result = process_csv_file(upload_path, session_folder)

    # --- Log the key numbers ---
    logger.info("[run_validations] Total records : %d", result["total_records"])
    logger.info("[run_validations] Valid records : %d", result["valid_records"])
    logger.info("[run_validations] Invalid       : %d", result["invalid_records"])
    logger.info("[run_validations] Duplicates    : %d", result["duplicate_records"])
    logger.info("[run_validations] Schema        : %s", result.get("schema", ""))
    print(f"[run_validations] Total records: {result['total_records']}")
    print(f"[run_validations] Valid records: {result['valid_records']}")
    print(f"[run_validations] Invalid      : {result['invalid_records']}")

    # --- Build summary ---
    original_filename = original_filename_for_upload(upload_path)
    generated_at = utc_now_iso()

    # Paths to every generated file (absolute, session-specific)
    session_files = {
        "cleaned":           result["cleaned_output"],
        "invalid_records":   result["invalid_records_path"],
        "error_report":      result["error_report"],
        "chunks_zip":        result["chunks_zip"],
    }

    summary = {
        "session_id":          session_id,
        "schema":              result.get("schema", "transaction"),
        "total_records":       result["total_records"],
        "valid_records":       result["valid_records"],
        "invalid_records":     result["invalid_records"],
        "duplicate_records":   result["duplicate_records"],
        "missing_records":     result.get("missing_records", 0),
        "violation_records":   result.get("violation_records", 0),
        "validation_rate":     result["validation_rate"],
        "validation_duration_s": result.get("validation_duration_s", 0),
        "original_filename":   original_filename,
        "generated_at":        generated_at,
        "session_files":       session_files,
        "downloads": {
            "original":          "/download/original",
            "cleaned":           "/download/cleaned",
            "invalid_records":   "/download/invalid-records",
            "validation_report": "/download/validation-report",
            "error_report":      "/download/error-report",
            "chunks":            "/download/chunks",
        },
    }

    # Write validation report CSV into session folder
    report_path = write_validation_report(summary, session_folder)
    summary["session_files"]["validation_report"] = str(report_path)

    # Persist summary to disk inside the session folder
    summary_path = session_folder / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Update the global pointer so /summary and download routes can find it
    write_current_summary_pointer(summary_path)

    logger.info("[run_validations] Session summary: %s", summary_path)
    logger.info("[run_validations] Generated files:")
    for key, fpath in session_files.items():
        logger.info("  %-20s %s", key, fpath)
        print(f"[run_validations]   {key}: {fpath}")

    logger.info("[run_validations] SESSION COMPLETE : %s", session_id)
    print(f"[run_validations] Session complete: {session_id}")

    return summary


# ---------------------------------------------------------------------------
# Generic download helper
# ---------------------------------------------------------------------------

def download_file(
    path: Path,
    download_name: str,
    mimetype: Optional[str] = None,
    missing_message: str = "Run validation before downloading this file.",
):
    if not path.is_file():
        return jsonify({"success": False, "error": missing_message}), 404

    final_name = sanitize_download_name(download_name, path.name)
    resolved_mimetype = mimetype or get_mimetype_for_path(path)
    response = send_file(
        path,
        as_attachment=True,
        download_name=final_name,
        mimetype=resolved_mimetype,
        conditional=True,
        max_age=0,
    )
    response.headers["Content-Type"] = resolved_mimetype
    response.headers["Content-Disposition"] = content_disposition(final_name)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/upload")
def upload_csv():
    logger.info("[/upload] Upload started")
    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file was uploaded."}), 400

        uploaded_file = request.files["file"]

        if uploaded_file.filename == "":
            return jsonify({"success": False, "error": "No file selected."}), 400

        if not is_allowed_csv(uploaded_file.filename):
            return jsonify({"success": False, "error": "Only CSV and XLSX files are supported."}), 400

        file_size = len(uploaded_file.read())
        uploaded_file.seek(0)
        min_size_bytes = 1 * 1024  # 1 KB

        if file_size < min_size_bytes:
            return jsonify({
                "success": False,
                "error": f"File must be at least 1 KB. Current size: {file_size / 1024:.2f} KB",
            }), 400

        logger.info("[/upload] File size: %.2f KB", file_size / 1024)
        logger.info("[/upload] Saving: %s", uploaded_file.filename)
        saved_path = save_uploaded_csv(uploaded_file)
        original_name = secure_filename(uploaded_file.filename or "transactions.csv")
        logger.info("[/upload] Saved to: %s", saved_path)

        return jsonify({
            "success": True,
            "message": "File uploaded successfully.",
            "filename": saved_path.name,
            "file_id": saved_path.name,
            "original_filename": original_name,
        }), 201

    except Exception as exc:
        logger.exception("[/upload] Unexpected error")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.post("/validate")
def validate_csv():
    logger.info("[/validate] Validation started")
    try:
        upload_path = get_upload_path()
        file_size_mb = upload_path.stat().st_size / (1024 * 1024)
        logger.info("[/validate] Processing: %s (%.2f MB)", upload_path, file_size_mb)

        summary = run_validations(upload_path)
        logger.info("[/validate] Validation complete | session_id=%s", summary.get("session_id"))

        return jsonify(summary), 200

    except FileNotFoundError as exc:
        logger.warning("[/validate] FileNotFoundError: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 400

    except (pd.errors.EmptyDataError, ValueError) as exc:
        logger.warning("[/validate] Data error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 400

    except KeyError as exc:
        logger.exception("[/validate] KeyError – missing column")
        return jsonify({"success": False, "error": f"Missing expected column: {exc}"}), 500

    except MemoryError:
        logger.exception("[/validate] MemoryError – file too large")
        return jsonify({
            "success": False,
            "error": "File is too large for current system resources. Please reduce file size and try again.",
        }), 413

    except Exception as exc:
        logger.exception("[/validate] Unexpected error")
        return jsonify({"success": False, "error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Combined upload + validate (single atomic request — preferred endpoint)
# ---------------------------------------------------------------------------

@app.post("/upload-and-validate")
def upload_and_validate():
    """
    Upload a CSV/XLSX and validate it in one atomic request.

    This is the PREFERRED endpoint because it guarantees the file that was
    just uploaded is exactly the file that gets validated — no pointer files,
    no glob fallbacks, no race conditions.

    Returns the full validation summary (same shape as /validate).
    """
    logger.info("[/upload-and-validate] Request received")
    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file was uploaded."}), 400

        uploaded_file = request.files["file"]

        if uploaded_file.filename == "":
            return jsonify({"success": False, "error": "No file selected."}), 400

        if not is_allowed_csv(uploaded_file.filename):
            return jsonify({"success": False, "error": "Only CSV and XLSX files are supported."}), 400

        # Read size without consuming the stream
        raw = uploaded_file.read()
        file_size = len(raw)
        uploaded_file.seek(0)

        min_size_bytes = 1 * 1024  # 1 KB
        if file_size < min_size_bytes:
            return jsonify({
                "success": False,
                "error": f"File must be at least 1 KB. Current size: {file_size / 1024:.2f} KB",
            }), 400

        logger.info("[/upload-and-validate] File: %s  Size: %.2f KB",
                    uploaded_file.filename, file_size / 1024)

        # Save the file
        saved_path = save_uploaded_csv(uploaded_file)
        logger.info("[/upload-and-validate] Saved to: %s", saved_path)

        # Validate immediately using the exact saved path — no filename lookup
        file_size_mb = saved_path.stat().st_size / (1024 * 1024)
        logger.info("[/upload-and-validate] Validating: %s (%.2f MB)", saved_path.name, file_size_mb)

        summary = run_validations(saved_path)

        logger.info(
            "[/upload-and-validate] DONE | session=%s total=%d valid=%d invalid=%d",
            summary.get("session_id"),
            summary.get("total_records", 0),
            summary.get("valid_records", 0),
            summary.get("invalid_records", 0),
        )

        return jsonify(summary), 200

    except (pd.errors.EmptyDataError, ValueError) as exc:
        logger.warning("[/upload-and-validate] Data error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 400

    except MemoryError:
        logger.exception("[/upload-and-validate] MemoryError")
        return jsonify({
            "success": False,
            "error": "File is too large for current system resources.",
        }), 413

    except Exception as exc:
        logger.exception("[/upload-and-validate] Unexpected error")
        return jsonify({"success": False, "error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Download routes – all read paths from the current session summary
# ---------------------------------------------------------------------------

@app.get("/download/original")
def download_original_file():
    try:
        upload_path, original_name = get_latest_upload_record()
    except FileNotFoundError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404

    metadata = read_latest_upload_metadata()
    orig_name = metadata.get("original_filename", "transactions.csv")
    ext = Path(orig_name).suffix or ".csv"
    download_name = f"original_transactions{ext}"

    logger.info("[/download/original] Serving: %s", upload_path)
    return download_file(
        upload_path,
        download_name,
        get_mimetype_for_path(upload_path),
        "No uploaded source file is available for download.",
    )


@app.get("/download/cleaned")
def download_cleaned_output():
    session_files = get_current_session_files()
    cleaned_path_str = session_files.get("cleaned", "")
    cleaned_path = Path(cleaned_path_str) if cleaned_path_str else Path("")

    metadata = read_latest_upload_metadata()
    original_filename = metadata.get("original_filename", "transactions.csv")
    original_ext = Path(original_filename).suffix or ".csv"
    cleaned_name = f"cleaned_output{original_ext}"

    logger.info("[/download/cleaned] Serving: %s", cleaned_path)
    return download_file(
        cleaned_path,
        cleaned_name,
        CSV_MIMETYPE if original_ext.lower() == ".csv" else get_mimetype_for_path(Path(cleaned_name)),
        "Run validation before downloading the cleaned file.",
    )


@app.get("/download/validation-report")
def download_validation_report():
    session_files = get_current_session_files()
    report_path_str = session_files.get("validation_report", "")
    report_path = Path(report_path_str) if report_path_str else Path("")

    report_name = "validation_report.xlsx"

    logger.info("[/download/validation-report] Serving: %s", report_path)
    return download_file(
        report_path,
        report_name,
        MIMETYPES_BY_EXTENSION[".xlsx"],
        "Run validation before downloading the validation report.",
    )


@app.get("/download/invalid-records")
def download_invalid_records():
    session_files = get_current_session_files()
    invalid_path_str = session_files.get("invalid_records", "")
    invalid_path = Path(invalid_path_str) if invalid_path_str else Path("")

    invalid_name = "invalid_records.csv"

    logger.info("[/download/invalid-records] Serving: %s", invalid_path)
    return download_file(
        invalid_path,
        invalid_name,
        CSV_MIMETYPE,
        "Run validation before downloading the invalid records file.",
    )


@app.get("/download/errors")
@app.get("/download/error-report")
def download_error_report():
    session_files = get_current_session_files()
    error_path_str = session_files.get("error_report", "")
    error_path = Path(error_path_str) if error_path_str else Path("")

    error_name = "error_report.csv"

    logger.info("[/download/error-report] Serving: %s", error_path)
    return download_file(
        error_path,
        error_name,
        CSV_MIMETYPE,
        "Run validation before downloading the error report.",
    )


@app.get("/download/chunks")
def download_chunks():
    session_files = get_current_session_files()
    chunks_zip_str = session_files.get("chunks_zip", "")
    chunks_path = Path(chunks_zip_str) if chunks_zip_str else Path("")

    logger.info("[/download/chunks] Serving: %s", chunks_path)
    return download_file(
        chunks_path,
        "chunks.zip",
        "application/zip",
        "Run validation before downloading chunk files.",
    )


# ---------------------------------------------------------------------------
# Summary endpoint
# ---------------------------------------------------------------------------

@app.get("/summary")
def get_summary():
    logger.info("[/summary] Summary requested")
    try:
        summary = read_current_summary()
        if not summary:
            logger.info("[/summary] No summary available")
            return jsonify({"error": "Run validation before requesting a summary."}), 404

        logger.info(
            "[/summary] session_id=%s total=%s valid=%s invalid=%s",
            summary.get("session_id"),
            summary.get("total_records"),
            summary.get("valid_records"),
            summary.get("invalid_records"),
        )
        return jsonify(summary), 200

    except Exception as exc:
        logger.exception("[/summary] Unexpected error")
        return jsonify({"success": False, "error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Error explanation endpoint
# ---------------------------------------------------------------------------

def explain_validation_error(error_message: str) -> Optional[str]:
    key = error_message.strip().lower()
    exact = ERROR_EXPLANATIONS.get(key)
    if exact:
        return exact

    keyword_rules = [
        (("duplicate",),        "This record repeats a unique identifier that already appears in the uploaded file."),
        (("missing",),          "A required field is blank. Fill the missing value and run validation again."),
        (("email",),            "The email value does not match a standard address format such as name@example.com."),
        (("country", "phone"),  "The country value is not supported by the configured phone-number rules."),
        (("phone",),            "The phone number does not match the expected digit count for the selected country."),
        (("date",),             "The date value is invalid or does not match an accepted format."),
        (("payment",),          "The payment mode is not one of the accepted values: Cash, Card, UPI, NetBanking, or Wallet."),
        (("amount",),           "The amount must be numeric and greater than zero."),
    ]

    for keywords, explanation in keyword_rules:
        if all(keyword in key for keyword in keywords):
            return explanation

    return None


@app.post("/explain-error")
def explain_error():
    """
    POST /explain-error
    Request  : { "error": "<error message>" }
    Response : { "explanation": "<human-readable explanation>" }
    """
    data = request.get_json(silent=True)

    if not data or "error" not in data:
        return jsonify({"error": "Request body must be JSON with an 'error' field."}), 400

    error_message: str = data["error"]

    if not isinstance(error_message, str) or not error_message.strip():
        return jsonify({"error": "'error' field must be a non-empty string."}), 400

    explanation = explain_validation_error(error_message)

    if explanation is None:
        return jsonify({"error": f"No explanation found for: '{error_message}'"}), 404

    return jsonify({"explanation": explanation}), 200


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check():
    return jsonify({
        "status": "ok",
        "service": "Transaction Validation Platform",
        "timestamp": utc_now_iso(),
        "version": "2.0.0",
    }), 200


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if sys.stdout.encoding != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    ensure_storage_folders()

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
        use_reloader=True,
        reloader_type="stat",
        extra_files=None,
        exclude_patterns=[
            str(UPLOAD_FOLDER / "*"),
            str(OUTPUT_FOLDER / "*"),
        ],
    )
