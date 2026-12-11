"""Basic, non-clinical checks for uploaded eye image files."""

from io import BytesIO
from typing import Any

from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

SUPPORTED_EYE_IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff")
SUPPORTED_EYE_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}
MAX_EYE_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024
MIN_EYE_IMAGE_SIDE = 224
MAX_EYE_IMAGE_SIDE = 8192


def inspect_eye_image_upload(image_bytes: bytes) -> dict[str, Any]:
    """Validate a common raster image and return a temporary normalized preview."""
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")
    if len(image_bytes) > MAX_EYE_IMAGE_UPLOAD_BYTES:
        raise ValueError("Each image must be 10 MB or smaller.")

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image_format = image.format
            width, height = image.size
            if image_format not in SUPPORTED_EYE_IMAGE_FORMATS:
                raise ValueError(
                    "Use a JPG/JPEG, PNG, WebP, BMP, or TIFF image."
                )
            if max(width, height) > MAX_EYE_IMAGE_SIDE:
                raise ValueError("Image dimensions must not exceed 8192 pixels per side.")
            image.verify()

        with Image.open(BytesIO(image_bytes)) as image:
            image.seek(0)
            preview = ImageOps.exif_transpose(image)
            preview.thumbnail((1600, 1600))
            preview = preview.convert("RGB")
            grayscale = preview.copy()
            grayscale.thumbnail((512, 512))
            grayscale = grayscale.convert("L")
            grayscale_stddev = ImageStat.Stat(grayscale).stddev[0]
            preview_buffer = BytesIO()
            preview.save(preview_buffer, format="PNG")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(
            "The upload is not a readable JPG/JPEG, PNG, WebP, BMP, or TIFF image."
        ) from exc

    warnings = []
    if min(width, height) < MIN_EYE_IMAGE_SIDE:
        warnings.append(
            "Resolution is below 224 x 224 pixels; use a larger image if available."
        )
    if grayscale_stddev < 4:
        warnings.append("The image has very little visible variation; verify the upload.")

    return {
        "format": image_format,
        "width": width,
        "height": height,
        "warnings": warnings,
        "preview_png": preview_buffer.getvalue(),
    }


def inspect_fundus_upload(image_bytes: bytes) -> dict[str, Any]:
    """Apply basic file checks to a claimed retinal/fundus screening upload."""
    return inspect_eye_image_upload(image_bytes)
