import csv
import json
import os
from pathlib import Path
import shutil

from PIL import Image, ImageOps


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
LABELS_PATH = DATA_DIR / "labels.csv"
OUTPUT_PATH = DATA_DIR / "ocr_results.csv"


def preprocess_image(image_path):
    with Image.open(image_path) as image:
        image = ImageOps.grayscale(image)
        image = ImageOps.autocontrast(image)
        image = image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)
        # Turn the scan into black text on a white background.
        return image.point(lambda pixel: 255 if pixel > 180 else 0)


def get_pytesseract():
    try:
        import pytesseract
    except ImportError as error:
        raise SystemExit(
            "Install pytesseract and the Tesseract OCR program before running this script."
        ) from error

    # Windows-only convenience fallback when Tesseract is installed in its default location.
    if not shutil.which("tesseract"):
        windows_tesseract = Path(os.environ.get("ProgramFiles", "C:\\Program Files")) / "Tesseract-OCR" / "tesseract.exe"
        if windows_tesseract.exists():
            pytesseract.pytesseract.tesseract_cmd = str(windows_tesseract)

    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError as error:
        raise SystemExit(
            "Tesseract OCR was not found. Install it and make sure it is on your PATH."
        ) from error
    return pytesseract


def run_ocr():
    pytesseract = get_pytesseract()

    if not LABELS_PATH.exists():
        raise SystemExit(f"Labels file not found: {LABELS_PATH}. Run generate_data.py first.")

    with LABELS_PATH.open("r", newline="", encoding="utf-8") as labels_file:
        labels = list(csv.DictReader(labels_file))

    results = []
    for label in labels:
        image_path = DATA_DIR / label["filename"]
        image = preprocess_image(image_path)
        # Note: layout-specific PSM uses the synthetic dataset's layout column.
        page_mode = 6 if label["layout"] == "A" else 11
        ocr_data = pytesseract.image_to_data(
            image,
            output_type=pytesseract.Output.DICT,
            config=f"--psm {page_mode}",
        )

        words = []
        for text, confidence in zip(ocr_data["text"], ocr_data["conf"]):
            text = text.strip()
            try:
                confidence = float(confidence)
            except ValueError:
                continue
            if text and confidence >= 0:
                words.append({"word": text, "confidence": round(confidence, 2)})

        mean_confidence = (
            round(sum(word["confidence"] for word in words) / len(words), 2)
            if words
            else ""
        )
        results.append(
            {
                "filename": label["filename"],
                "document_class": label["document_class"],
                "layout": label["layout"],
                "text": " ".join(word["word"] for word in words),
                "word_confidences": json.dumps(words),
                "mean_confidence": mean_confidence,
            }
        )

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as output_file:
        fieldnames = (
            "filename",
            "document_class",
            "layout",
            "text",
            "word_confidences",
            "mean_confidence",
        )
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"OCR processed {len(results)} images. Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    run_ocr()