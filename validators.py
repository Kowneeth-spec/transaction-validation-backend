"""
validators.py
=============
Comprehensive validation engine for transaction datasets.

Handles ANY combination of:
  - Order-level data    : order_id, order_date, order_status, currency, order_total / amount
  - Product-level data  : product_id, product_name, product_category, quantity, unit_price
  - Payment mode data   : payment_mode, payment_method, payment_type
  - Contact data        : phone, email, country
  - Identity / IDs      : transaction_id, customer_id

Schema is detected automatically from column headers.  If a column is present
it is validated regardless of which "schema type" was detected — this allows
combined datasets (e.g. orders with product lines and payment info in one CSV).

Phone-number rules are loaded from  phone_rules.json  at import time.
To add or update country rules edit that file — no code changes required.
"""

import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Union

import pandas as pd

# ---------------------------------------------------------------------------
# Load phone rules from config file
# ---------------------------------------------------------------------------
_RULES_FILE = Path(__file__).resolve().parent / "phone_rules.json"


def _load_phone_rules() -> Dict[str, Union[int, List[int]]]:
    try:
        raw: dict = json.loads(_RULES_FILE.read_text(encoding="utf-8"))
        rules: Dict[str, Union[int, List[int]]] = {}
        for country, cfg in raw.items():
            if country.startswith("_"):
                continue
            length = cfg.get("length")
            if isinstance(length, list):
                rules[country] = [int(x) for x in length]
            elif length is not None:
                rules[country] = int(length)
        return rules
    except Exception as exc:
        print(f"[validators] WARNING: could not load phone_rules.json — {exc}")
        return {"India": 10, "Singapore": 8, "USA": 10, "UK": [10, 11],
                "Canada": 10, "Australia": 9}


PHONE_RULES: Dict[str, Union[int, List[int]]] = _load_phone_rules()

# ---------------------------------------------------------------------------
# Date / time formats
# ---------------------------------------------------------------------------
ACCEPTED_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%m-%d-%Y",
    "%Y/%m/%d",
)
DATE_FORMAT_PATTERNS = {
    "%Y-%m-%d": r"^\d{4}-\d{2}-\d{2}$",
    "%d/%m/%Y": r"^\d{2}/\d{2}/\d{4}$",
    "%m/%d/%Y": r"^\d{2}/\d{2}/\d{4}$",
    "%d-%m-%Y": r"^\d{2}-\d{2}-\d{4}$",
    "%m-%d-%Y": r"^\d{2}-\d{2}-\d{4}$",
    "%Y/%m/%d": r"^\d{4}/\d{2}/\d{2}$",
}

ACCEPTED_DATETIME_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
)

ACCEPTED_TIME_FORMATS = ("%H:%M:%S", "%H:%M")
TIME_FORMAT_PATTERNS = {
    "%H:%M:%S": r"^\d{2}:\d{2}:\d{2}$",
    "%H:%M":    r"^\d{2}:\d{2}$",
}

# ---------------------------------------------------------------------------
# Allowed values
# ---------------------------------------------------------------------------
ALLOWED_PAYMENT_MODES: Set[str] = {
    "UPI", "CARD", "CREDIT_CARD", "DEBIT_CARD", "CREDIT CARD", "DEBIT CARD",
    "NETBANKING", "NET_BANKING", "NET BANKING",
    "WALLET", "MOBILE_WALLET", "MOBILE WALLET",
    "PAYPAL", "PAYNOW", "APPLE_PAY", "GOOGLE_PAY",
    "KLARNA", "AFTERPAY", "STRIPE",
    "BANK_TRANSFER", "BANK TRANSFER", "WIRE_TRANSFER", "WIRE TRANSFER",
    "ACH", "CHECK", "CHEQUE",
    "NET30", "NET60", "COD", "CASH_ON_DELIVERY", "CASH ON DELIVERY",
    "CRYPTO", "CASH",
}

ALLOWED_ORDER_STATUSES: Set[str] = {
    "PENDING", "CONFIRMED", "PROCESSING", "SHIPPED",
    "DELIVERED", "CANCELLED", "CANCELED", "RETURNED",
    "COMPLETED", "HOLD", "REFUNDED", "FAILED",
}

ALLOWED_CURRENCIES: Set[str] = {
    "USD", "EUR", "GBP", "SGD", "INR", "AUD", "CAD", "JPY",
    "CNY", "MYR", "THB", "PHP", "IDR", "VND", "NZD", "BRL",
    "MXN", "ZAR", "AED", "CHF", "HKD", "KRW", "SEK", "NOK",
}

EMAIL_RE = re.compile(
    r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
)

# ---------------------------------------------------------------------------
# Schema constants
# ---------------------------------------------------------------------------
SCHEMA_TRANSACTION  = "transaction"
SCHEMA_CUSTOMER     = "customer"
SCHEMA_ORDER        = "order"
SCHEMA_PRODUCT      = "product"
SCHEMA_COMBINED     = "combined"

TRANSACTION_REQUIRED_COLUMNS = ["transaction_id", "customer_id", "amount", "transaction_date"]
CUSTOMER_REQUIRED_COLUMNS    = ["customer_id", "full_name", "phone_number", "city", "signup_date"]
ORDER_REQUIRED_COLUMNS       = ["order_id", "order_date", "order_total", "order_status"]
PRODUCT_REQUIRED_COLUMNS     = ["product_id", "product_name", "product_category", "unit_price", "quantity"]

REQUIRED_COLUMNS = TRANSACTION_REQUIRED_COLUMNS

_TRANSACTION_INDICATORS = {"transaction_id", "amount"}
_CUSTOMER_INDICATORS    = {"full_name", "email", "signup_date"}
_ORDER_INDICATORS       = {"order_id", "order_date", "order_total", "order_status"}
_PRODUCT_INDICATORS     = {"product_id", "product_name", "product_category", "unit_price"}

_ORDER_MINIMUM   = {"order_id", "order_date"}
_PRODUCT_MINIMUM = {"product_id", "product_name"}
_PAYMENT_MINIMUM = {"payment_mode", "payment_method", "payment_type"}


# ---------------------------------------------------------------------------
# Schema detection
# ---------------------------------------------------------------------------

def detect_schema(columns: Iterable[str]) -> str:
    col_set = set(columns)

    has_order_core   = len(_ORDER_INDICATORS   & col_set) >= 2
    has_product_core = len(_PRODUCT_INDICATORS & col_set) >= 2
    has_payment_core = bool(_PAYMENT_MINIMUM   & col_set)

    if (has_order_core and has_product_core) or (has_order_core and has_payment_core):
        return SCHEMA_COMBINED
    if len(_ORDER_INDICATORS & col_set) >= 3:
        return SCHEMA_ORDER
    if len(_PRODUCT_INDICATORS & col_set) >= 3:
        return SCHEMA_PRODUCT
    if _TRANSACTION_INDICATORS & col_set:
        return SCHEMA_TRANSACTION
    if _CUSTOMER_INDICATORS & col_set:
        return SCHEMA_CUSTOMER
    if "customer_id" in col_set and "transaction_id" not in col_set:
        return SCHEMA_CUSTOMER
    return SCHEMA_TRANSACTION


def get_required_columns(schema: str) -> List[str]:
    if schema == SCHEMA_CUSTOMER:
        return CUSTOMER_REQUIRED_COLUMNS
    if schema == SCHEMA_ORDER:
        return ORDER_REQUIRED_COLUMNS
    if schema == SCHEMA_PRODUCT:
        return PRODUCT_REQUIRED_COLUMNS
    if schema == SCHEMA_COMBINED:
        return ["order_id", "order_date"]
    return TRANSACTION_REQUIRED_COLUMNS


# ---------------------------------------------------------------------------
# Column utilities
# ---------------------------------------------------------------------------

def normalize_column_name(column_name: str) -> str:
    normalized = str(column_name).strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    return normalized.strip("_")


def normalize_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    normalized = dataframe.copy()
    normalized.columns = [normalize_column_name(c) for c in normalized.columns]
    return normalized


def is_missing(value) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip() in ("", "nan", "none", "null", "n/a", "na", "-")


def get_column_value(row: pd.Series, *column_names):
    for col in column_names:
        if col in row.index:
            return row[col]
    return None


def first_present_col(dataframe: pd.DataFrame, *candidates: str) -> Optional[str]:
    for col in candidates:
        if col in dataframe.columns:
            return col
    return None


# ---------------------------------------------------------------------------
# Phone validator
# ---------------------------------------------------------------------------

def validate_phone(phone, country: Optional[str] = None, field_name: str = "phone") -> List[str]:
    if is_missing(phone):
        return [f"{field_name} is missing."]

    phone_str = str(phone).strip()
    try:
        as_float = float(phone_str)
        if as_float == int(as_float):
            phone_str = str(int(as_float))
    except (ValueError, OverflowError):
        pass

    digits = re.sub(r"\D", "", phone_str)

    if not digits:
        return [f"{field_name} must contain digits only; '{phone_str}' has none."]

    if country and not is_missing(country):
        entered = str(country).strip()
        country_key = next((k for k in PHONE_RULES if k.lower() == entered.lower()), None)
        if country_key is None:
            supported = ", ".join(sorted(PHONE_RULES))
            return [f"Country '{entered}' is not in the phone-validation config. Supported: {supported}."]

        rule = PHONE_RULES[country_key]
        allowed_lengths: List[int] = rule if isinstance(rule, list) else [rule]

        if len(digits) not in allowed_lengths:
            expected_str = " or ".join(str(l) for l in allowed_lengths)
            return [
                f"{field_name} must be {expected_str} digits for {country_key}; "
                f"found {len(digits)} digits."
            ]
        return []

    all_accepted = set()
    for rule in PHONE_RULES.values():
        if isinstance(rule, list):
            all_accepted.update(rule)
        else:
            all_accepted.add(rule)

    if len(digits) not in all_accepted:
        return [
            f"{field_name} has {len(digits)} digits, which does not match any "
            f"configured country length ({', '.join(str(l) for l in sorted(all_accepted))})."
        ]
    return []


def _get_country_code(country_key: str) -> str:
    try:
        raw = json.loads(_RULES_FILE.read_text(encoding="utf-8"))
        return raw.get(country_key, {}).get("country_code", "?").lstrip("+")
    except Exception:
        return "?"


# ---------------------------------------------------------------------------
# Date / time validators
# ---------------------------------------------------------------------------

def validate_date(value, field_name: str = "date") -> List[str]:
    if is_missing(value):
        return [f"{field_name} is missing."]

    text = str(value).strip()

    parsed_dt = None
    for fmt in ACCEPTED_DATETIME_FORMATS:
        try:
            parsed_dt = datetime.strptime(text, fmt)
            break
        except ValueError:
            continue

    if parsed_dt is None:
        for fmt in ACCEPTED_DATE_FORMATS:
            pattern = DATE_FORMAT_PATTERNS.get(fmt, "")
            if pattern and not re.match(pattern, text):
                continue
            try:
                parsed_dt = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue

    if parsed_dt is None:
        return [
            f"{field_name} '{text}' is not a recognised date/datetime. "
            f"Accepted: YYYY-MM-DD, DD/MM/YYYY, MM/DD/YYYY, YYYY-MM-DD HH:MM:SS, etc."
        ]

    # Reject future dates
    from datetime import timezone
    now = datetime.now(timezone.utc) if parsed_dt.tzinfo else datetime.now()
    if parsed_dt > now:
        return [f"{field_name} '{text}' cannot be a future date."]

    return []


def validate_time(value, field_name: str = "time") -> List[str]:
    if is_missing(value):
        return [f"{field_name} is missing."]

    text = str(value).strip()
    for fmt in ACCEPTED_TIME_FORMATS:
        if not re.match(TIME_FORMAT_PATTERNS[fmt], text):
            continue
        try:
            datetime.strptime(text, fmt)
            return []
        except ValueError:
            continue

    return [f"{field_name} must be HH:MM:SS or HH:MM (24-hour); got '{text}'."]


# ---------------------------------------------------------------------------
# Field validators
# ---------------------------------------------------------------------------

def validate_email(value, field_name: str = "email") -> List[str]:
    if is_missing(value):
        return [f"{field_name} is missing."]
    if not EMAIL_RE.match(str(value).strip()):
        return [f"{field_name} '{str(value).strip()}' is not a valid email address."]
    return []


def validate_payment(value, field_name: str = "payment_mode") -> List[str]:
    if is_missing(value):
        return [f"{field_name} is missing."]
    raw = str(value).strip()
    if raw.upper() not in ALLOWED_PAYMENT_MODES:
        allowed = ", ".join(sorted(ALLOWED_PAYMENT_MODES))
        return [f"{field_name} '{raw}' is not recognised. Accepted: {allowed}."]
    return []


def validate_amount(value, field_name: str = "amount") -> List[str]:
    if is_missing(value):
        return [f"{field_name} is missing."]
    try:
        amount = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return [f"{field_name} '{value}' must be a valid number."]
    if amount <= 0:
        return [f"{field_name} must be greater than 0; got {amount}."]
    return []


def validate_currency(value, field_name: str = "currency") -> List[str]:
    if is_missing(value):
        return [f"{field_name} is missing."]
    code = str(value).strip().upper()
    if code not in ALLOWED_CURRENCIES:
        return [f"{field_name} '{code}' is not a recognised ISO 4217 currency code."]
    return []


def validate_order_status(value, field_name: str = "order_status") -> List[str]:
    if is_missing(value):
        return [f"{field_name} is missing."]
    status = str(value).strip().upper()
    if status not in ALLOWED_ORDER_STATUSES:
        allowed = ", ".join(sorted(ALLOWED_ORDER_STATUSES))
        return [f"{field_name} '{str(value).strip()}' is not valid. Accepted: {allowed}."]
    return []


def validate_product_category(value, field_name: str = "product_category") -> List[str]:
    if is_missing(value):
        return [f"{field_name} is missing."]
    category = str(value).strip()
    if len(category) < 2:
        return [f"{field_name} must be at least 2 characters; got '{category}'."]
    return []


def validate_quantity(value, field_name: str = "quantity") -> List[str]:
    if is_missing(value):
        return [f"{field_name} is missing."]
    try:
        qty = float(str(value).replace(",", "").strip())
        if qty != int(qty) or qty <= 0:
            return [f"{field_name} must be a positive whole number; got {value}."]
    except (TypeError, ValueError):
        return [f"{field_name} '{value}' must be a valid number."]
    return []


def validate_positive_number(value, field_name: str) -> List[str]:
    if is_missing(value):
        return [f"{field_name} is missing."]
    try:
        num = float(str(value).replace(",", "").strip())
        if num <= 0:
            return [f"{field_name} must be greater than 0; got {num}."]
    except (TypeError, ValueError):
        return [f"{field_name} '{value}' must be a valid number."]
    return []


# ---------------------------------------------------------------------------
# Legacy row-level helper
# ---------------------------------------------------------------------------

def validate_missing_values(
    row: pd.Series,
    required_columns: Iterable[str] = TRANSACTION_REQUIRED_COLUMNS,
) -> List[str]:
    messages = []
    for col in required_columns:
        if col not in row.index:
            messages.append(f"Required column '{col}' is missing from dataset.")
        elif is_missing(row[col]):
            messages.append(f"{col} is missing.")
    return messages


# ---------------------------------------------------------------------------
# DataFrame-level duplicate check
# ---------------------------------------------------------------------------

def validate_duplicate(
    dataframe: pd.DataFrame,
    subset: Optional[Iterable[str]] = None,
) -> Dict[int, List[str]]:
    if subset is None:
        for candidate in ("transaction_id", "order_id", "customer_id", "product_id"):
            if candidate in dataframe.columns:
                subset = [candidate]
                break

    if subset is None:
        return {}

    subset = [c for c in subset if c in dataframe.columns]
    if not subset:
        return {}

    dup_mask = dataframe.duplicated(subset=subset, keep=False)
    if len(subset) == 1:
        dup_mask = dup_mask & ~dataframe[subset[0]].map(is_missing)

    label = ", ".join(subset)
    return {
        int(i): [f"Duplicate record found for {label}."]
        for i in dataframe.index[dup_mask]
    }


# ---------------------------------------------------------------------------
# Comprehensive column-presence-driven validator
# ---------------------------------------------------------------------------

def validate_all_present_fields(
    dataframe: pd.DataFrame,
    errors: Dict[int, List[dict]],
    add_error_fn,
) -> None:
    cols = set(dataframe.columns)

    phone_col    = first_present_col(dataframe, "phone", "phone_number", "mobile",
                                     "contact_phone", "customer_phone")
    payment_col  = first_present_col(dataframe, "payment_mode", "payment_method",
                                     "payment_type", "payment", "mode")
    email_col    = first_present_col(dataframe, "email", "email_address", "customer_email")
    currency_col = first_present_col(dataframe, "currency", "currency_code")
    price_col    = first_present_col(dataframe, "unit_price", "price",
                                     "item_price", "selling_price")
    qty_col      = first_present_col(dataframe, "quantity", "qty", "units", "item_quantity")

    date_cols = [c for c in cols if any(
        token in c for token in ("date", "_dt", "datetime", "timestamp")
    )]
    time_cols = [c for c in cols if "time" in c and c not in date_cols]

    for idx, row in dataframe.iterrows():
        country = get_column_value(row, "country", "country_code")

        if phone_col and not is_missing(row.get(phone_col)):
            for m in validate_phone(row[phone_col], country, field_name=phone_col):
                add_error_fn(errors, idx, phone_col, "Invalid Phone", m)

        if payment_col and not is_missing(row.get(payment_col)):
            for m in validate_payment(row[payment_col], field_name=payment_col):
                add_error_fn(errors, idx, payment_col, "Invalid Payment Mode", m)

        if email_col and not is_missing(row.get(email_col)):
            for m in validate_email(row[email_col], field_name=email_col):
                add_error_fn(errors, idx, email_col, "Invalid Email", m)

        if currency_col and not is_missing(row.get(currency_col)):
            for m in validate_currency(row[currency_col], field_name=currency_col):
                add_error_fn(errors, idx, currency_col, "Invalid Currency", m)

        if "order_status" in cols and not is_missing(row.get("order_status")):
            for m in validate_order_status(row["order_status"]):
                add_error_fn(errors, idx, "order_status", "Invalid Status", m)

        for amt_col in ("amount", "order_total", "total_amount", "subtotal",
                        "grand_total", "invoice_amount", "paid_amount"):
            if amt_col in cols and not is_missing(row.get(amt_col)):
                for m in validate_amount(row[amt_col], field_name=amt_col):
                    add_error_fn(errors, idx, amt_col, "Invalid Amount", m)

        if price_col and not is_missing(row.get(price_col)):
            for m in validate_positive_number(row[price_col], field_name=price_col):
                add_error_fn(errors, idx, price_col, "Invalid Price", m)

        if qty_col and not is_missing(row.get(qty_col)):
            for m in validate_quantity(row[qty_col], field_name=qty_col):
                add_error_fn(errors, idx, qty_col, "Invalid Quantity", m)

        if "product_category" in cols and not is_missing(row.get("product_category")):
            for m in validate_product_category(row["product_category"]):
                add_error_fn(errors, idx, "product_category", "Invalid Category", m)

        for dc in date_cols:
            if not is_missing(row.get(dc)):
                for m in validate_date(row[dc], field_name=dc):
                    add_error_fn(errors, idx, dc, "Invalid Date", m)

        for tc in time_cols:
            if not is_missing(row.get(tc)):
                for m in validate_time(row[tc], field_name=tc):
                    add_error_fn(errors, idx, tc, "Invalid Time", m)


# ---------------------------------------------------------------------------
# High-level report builder (legacy callers)
# ---------------------------------------------------------------------------

def build_validation_report(dataframe: pd.DataFrame) -> dict:
    schema   = detect_schema(dataframe.columns.tolist())
    required = get_required_columns(schema)

    row_errors: Dict[int, List[str]] = defaultdict(list)
    schema_issues: List[str] = []

    missing_cols = [c for c in required if c not in dataframe.columns]
    if missing_cols:
        schema_issues.append(f"Missing required columns: {', '.join(missing_cols)}.")

    for idx, msgs in validate_duplicate(dataframe).items():
        row_errors[idx].extend(msgs)

    err_dict: Dict[int, List[dict]] = {}

    def _add(errors, row_idx, field, etype, msg):
        errors.setdefault(int(row_idx), []).append({
            "Row Number": int(row_idx) + 2,
            "Field Name": field,
            "Error Type": etype,
            "Description": msg,
        })
        row_errors[row_idx].append(msg)

    validate_all_present_fields(dataframe, err_dict, _add)

    invalid_rows = [
        {"row_number": int(idx) + 2, "errors": msgs}
        for idx, msgs in sorted(row_errors.items()) if msgs
    ]

    total         = int(len(dataframe))
    invalid_count = len(invalid_rows)

    return {
        "schema":        schema,
        "is_valid":      not schema_issues and invalid_count == 0,
        "schema_issues": schema_issues,
        "invalid_rows":  invalid_rows,
        "summary": {
            "total_rows":   total,
            "valid_rows":   total - invalid_count,
            "invalid_rows": invalid_count,
        },
        "_row_errors_by_index": {
            int(idx): msgs for idx, msgs in row_errors.items() if msgs
        },
    }
