"""Bounded, in-memory decoding for inspection uploads."""

from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 8_000_000
MAX_IMAGE_SIDE = 4096


class UploadError(ValueError):
    """A safe, client-facing image-validation failure."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def decode_upload(data: bytes) -> Image.Image:
    """Decode a single JPEG or PNG into its displayed RGB orientation."""
    if not data:
        raise UploadError("Choose a JPEG or PNG image.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError("Image exceeds the 10 MiB upload limit.", 413)
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as source:
            width, height = source.size
            if max(width, height) > MAX_IMAGE_SIDE or width * height > MAX_IMAGE_PIXELS:
                raise UploadError("Image exceeds 4096 pixels per side or 8 million decoded pixels.", 413)
            if getattr(source, "n_frames", 1) != 1:
                raise UploadError("Choose a single-frame JPEG or PNG.", 415)
            source.load()
            with ImageOps.exif_transpose(source) as oriented:
                return oriented.convert("RGB")
    except Image.DecompressionBombError as error:
        raise UploadError("Image exceeds the decoded pixel limit.", 413) from error
    except UnidentifiedImageError as error:
        raise UploadError("Unable to identify a valid JPEG or PNG image.", 415) from error
    except (OSError, SyntaxError, ValueError) as error:
        if isinstance(error, UploadError):
            raise
        raise UploadError("Image is corrupted or cannot be decoded.") from error
