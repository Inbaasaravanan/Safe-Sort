from pathlib import Path
from PIL import Image

from app.ml.preprocessing import validate_and_load_rgb
from app.utils.security import is_allowed_image_filename, safe_unique_filename


def validate_upload_filename(filename: str) -> str | None:
    if not filename:
        return "Please select an image file to analyze."
    if not is_allowed_image_filename(filename):
        return "Unsupported file format. Upload JPG, PNG, or WEBP images only."
    return None


def save_validated_upload(file_storage, upload_dir: str | Path) -> tuple[str, Path, Image.Image]:
    """Save uploaded image safely with UUID filename and validate RGB readability."""
    dest_dir = Path(upload_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    stored_name = safe_unique_filename(file_storage.filename)
    saved_path = dest_dir / stored_name
    file_storage.save(saved_path)

    if not saved_path.exists() or saved_path.stat().st_size == 0:
        saved_path.unlink(missing_ok=True)
        raise ValueError("Uploaded image file is empty (0 bytes).")

    try:
        rgb_image = validate_and_load_rgb(saved_path)
    except ValueError:
        saved_path.unlink(missing_ok=True)
        raise

    return stored_name, saved_path, rgb_image
