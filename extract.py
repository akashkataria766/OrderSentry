import csv
import json
import re
from datetime import datetime
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OCR_PATH = DATA_DIR / "ocr_results.csv"
LABELS_PATH = DATA_DIR / "labels.csv"
OUTPUT_PATH = DATA_DIR / "extractions.csv"
FIELDS = ("patient_name", "date_of_birth", "test_name", "doctor_name", "document_date")
TEST_NAMES = ("Basic Metabolic Panel", "Thyroid Panel", "Lipid Panel", "Urinalysis", "CBC")
LOW_CONFIDENCE = 60.0
DATE_PATTERN = r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{4})"


def extract_fields(text):
    fields = {field: "" for field in FIELDS}

    patterns = {
        "patient_name": r"\b(?:Patient|Billed To)\s*:?\s*([A-Z][A-Za-z'-]+\s+[A-Z][A-Za-z'-]+)\b",
        "date_of_birth": rf"\b(?:Date of Birth|Birth Date|DOB)\s*:?\s*({DATE_PATTERN})\b",
        "doctor_name": r"\b(?:Ordering Clinician|Reporting Clinician|Doctor)\s*:?\s*(Dr\.?\s+[A-Z][A-Za-z'-]+\s+[A-Z][A-Za-z'-]+)\b",
        "document_date": rf"\b(?:Order Date|Document Date|Report Date|Service Date|Date(?!\s+of\s+Birth))\s*:?\s*({DATE_PATTERN})\b",
    }
    for field, pattern in patterns.items():
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            fields[field] = match.group(1).strip()

    test_pattern = r"\b(" + "|".join(re.escape(name) for name in TEST_NAMES) + r")\b"
    test_match = re.search(test_pattern, text, flags=re.IGNORECASE)
    if test_match:
        fields["test_name"] = next(
            name for name in TEST_NAMES if name.casefold() == test_match.group(1).casefold()
        )
    return fields


def confidence_for_value(value, words):
    value_tokens = {re.sub(r"[^a-z0-9]", "", token.casefold()) for token in value.split()}
    matches = [
        float(word["confidence"])
        for word in words
        if re.sub(r"[^a-z0-9]", "", word["word"].casefold()) in value_tokens
    ]
    return round(sum(matches) / len(matches), 2) if matches else ""


def date_is_valid(value):
    if not value:
        return False
    for date_format in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%m-%d-%Y", "%d-%m-%Y"):
        try:
            datetime.strptime(value, date_format)
            return True
        except ValueError:
            pass
    return False


def find_flags(fields, confidences):
    flags = []
    for field in FIELDS:
        value = fields[field]
        if not value:
            flags.append(f"{field}:missing")
        elif field in ("date_of_birth", "document_date") and not date_is_valid(value):
            flags.append(f"{field}:invalid")

        confidence = confidences[field]
        if value and (confidence == "" or confidence < LOW_CONFIDENCE):
            flags.append(f"{field}:low_confidence")
    return flags


def normalized(value):
    return " ".join(str(value).casefold().split())


def main():
    if not OCR_PATH.exists() or not LABELS_PATH.exists():
        raise SystemExit("OCR results or labels are missing. Run generate_data.py and ocr.py first.")

    with OCR_PATH.open("r", newline="", encoding="utf-8") as csv_file:
        ocr_rows = list(csv.DictReader(csv_file))

    extracted_rows = []
    for row in ocr_rows:
        fields = extract_fields(str(row.get("text", "")))
        words = json.loads(row.get("word_confidences", "") or "[]")
        confidences = {field: confidence_for_value(fields[field], words) for field in FIELDS}
        flags = find_flags(fields, confidences) if row["document_class"] == "lab_order" else []
        extracted_rows.append(
            {
                "filename": row["filename"],
                "document_class": row["document_class"],
                "layout": row["layout"],
                **fields,
                **{f"{field}_confidence": confidences[field] for field in FIELDS},
                "flags": ";".join(flags),
            }
        )

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=extracted_rows[0].keys())
        writer.writeheader()
        writer.writerows(extracted_rows)

    with LABELS_PATH.open("r", newline="", encoding="utf-8") as csv_file:
        truth_rows = [
            row for row in csv.DictReader(csv_file)
            if row["layout"] == "C" and row["document_class"] == "lab_order"
        ]

    predictions = {row["filename"]: row for row in extracted_rows}
    print("Exact-match accuracy on layout C lab orders:")
    for field in FIELDS:
        correct = sum(
            normalized(predictions[row["filename"]][field]) == normalized(row[field])
            for row in truth_rows
        )
        total = len(truth_rows)
        accuracy = correct / total if total else 0
        print(f"{field}: {correct}/{total} = {accuracy:.1%}")
    print(f"Extracted fields and flags saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()