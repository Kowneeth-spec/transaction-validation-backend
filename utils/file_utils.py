from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {".csv", ".xls", ".xlsx"}


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def save_upload(file: FileStorage, upload_folder: Path) -> Path:
    upload_folder.mkdir(parents=True, exist_ok=True)
    original_name = secure_filename(file.filename or "transactions.csv")
    suffix = Path(original_name).suffix.lower() or ".csv"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    saved_name = f"{Path(original_name).stem}-{timestamp}-{uuid4().hex[:8]}{suffix}"
    destination = upload_folder / saved_name
    file.save(destination)
    return destination
