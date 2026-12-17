from pathlib import Path

from text_input_guardrail import InputGuardrailError


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def image_path_from_input(text: str) -> Path | None:
    parts = text.split(maxsplit=1)
    if not parts:
        return None
    explicit_image = parts[0].lower() == "/image"
    if explicit_image and len(parts) == 1:
        raise InputGuardrailError("Enter an image path after /image.")

    filename = parts[1] if explicit_image else text
    if len(filename) > 1 and filename[0] == filename[-1] and filename[0] in "\"'":
        filename = filename[1:-1]
    path = Path(filename)
    if not explicit_image and path.suffix.lower() not in IMAGE_EXTENSIONS:
        return None
    try:
        path = path.expanduser()
    except RuntimeError as exc:
        raise InputGuardrailError("Could not resolve the image path.") from exc
    if (
        explicit_image
        or path.is_file()
        or filename.startswith(("/", "~/", "./", "../"))
        or not any(c.isspace() for c in filename)
    ):
        return path
    return None


def extract_image_text(path: Path) -> str:
    if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
        raise InputGuardrailError("Enter the path of an existing supported image file.")

    try:
        from liteparse import LiteParse, ParseError
    except ImportError as exc:
        raise InputGuardrailError("Run the chatbot in the resume environment to use LiteParse.") from exc

    try:
        parser = LiteParse(
            ocr_backend="ocria-nano",
            output_format="markdown",
            ocr_failure_fatal=True,
            quiet=True,
        )
        result = parser.parse(str(path))
    except (ParseError, OSError, RuntimeError, ValueError) as exc:
        raise InputGuardrailError("Could not read the image with OCR model ocria-nano.") from exc

    text = (result.text or "").strip()
    if not text:
        raise InputGuardrailError("No readable text found in the image. Try a clearer image or type the question.")
    return text
