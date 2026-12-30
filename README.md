# OrderSentry

A lightweight, fake-data document-intake prototype inspired by the general problem of healthcare lab orders stalling before scheduling. It is **not** affiliated with `myonsitehealthcare.in` and does not use any real organization's systems or data.

> **Warning — Fake Data Only**
> Use generated or synthetic documents only. **Do not upload real patient information.** OrderSentry is not a clinical or HIPAA-compliant system, does not make care decisions, and requires human review for every extracted order.

## Problem and Solution

**Problem:** Clinics and labs frequently receive scanned documents (orders, reports, invoices, referral notes) where valid lab orders can get mixed with other paperwork or stall unscheduled when key fields are missing or misread by OCR.

**Solution:** OrderSentry demonstrates an end-to-end human-in-the-loop workflow:
1. Generates synthetic scanned documents across four document classes and three layouts.
2. Runs Tesseract OCR with image preprocessing and records per-word confidence scores.
3. Classifies each document using a NumPy TF-IDF + softmax logistic regression model trained on layouts A/B and tested on held-out layout C.
4. Extracts key lab-order fields with regex rules and flags missing, invalid, or low-confidence values.
5. Serves a plain-HTML review web app (`web_app.py`) backed by SQLite where a reviewer inspects/edits fields, saves orders, monitors an overdue scheduling alert threshold, and marks orders scheduled.

## Architecture and Data Flow

```mermaid
flowchart LR
    A["generate_data.py<br/>200 fake PNGs + labels.csv"] --> B["ocr.py<br/>Preprocess + Tesseract OCR"]
    B --> C["data/ocr_results.csv<br/>Text + word confidences"]
    C --> D["train.py<br/>NumPy TF-IDF + softmax"]
    D --> E["models/document_classifier.joblib"]
    C --> F["extract.py<br/>Regex fields + quality flags"]
    F --> G["data/extractions.csv"]
    E --> H["web_app.py<br/>http://127.0.0.1:8511"]
    F --> H
    C --> H
    H --> I["data/orders.sqlite3<br/>Queue + scheduling alerts"]
```

At upload time in `web_app.py`, filenames that match an entry in `data/ocr_results.csv` reuse the cached OCR text and word confidences for fast demos; any new filename is processed live with Tesseract OCR (`--psm 11`).

## Project Structure

```text
OrderSentry/
├── generate_data.py         # Generates 200 synthetic PNGs (4 classes × 50) and data/labels.csv
├── ocr.py                   # Image preprocessing and Tesseract OCR pipeline
├── train.py                 # NumPy TF-IDF (unigrams + bigrams) + softmax classifier
├── extract.py               # Regex field extraction, date validation, and quality flags
├── web_app.py               # Primary plain-HTML/HTTP review app (http://127.0.0.1:8511)
├── app.py                   # Optional alternate Streamlit demo (not required)
├── requirements.txt         # Core Python dependencies (4 packages)
├── samples/                 # 4 representative synthetic PNGs for preview and quick testing
│   ├── lab_order_layout_A.png
│   ├── lab_order_layout_B.png
│   ├── lab_order_layout_C.png
│   └── invoice_layout_A.png
└── data/
    ├── labels.csv           # Synthetic ground-truth labels (200 rows)
    ├── ocr_results.csv      # Cached OCR text and word-confidence JSON (200 rows)
    └── extractions.csv      # Extracted fields and review flags (200 rows)
```

Runtime/generated artifacts ignored by Git: `.venv/`, `.venv312/`, `__pycache__/`, `data/orders.sqlite3`, `models/`, and the bulk 200 generated PNG folders (`data/lab_order/`, `data/lab_report/`, `data/invoice/`, `data/other/`), which are regenerated deterministically (`SEED = 42`) by `python generate_data.py`.

## Setup

### 1. Python Environment (Python 3.10+)

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Core dependencies in `requirements.txt`: `Pillow`, `pytesseract`, `numpy`, and `joblib`.

*Optional alternate demo:* `app.py` is a Streamlit alternative and is **not** required to run the main app. If you want to try it, install `streamlit>=1.30` separately and run `streamlit run app.py`.

### 2. Tesseract OCR Binary

Install Tesseract OCR separately and ensure `tesseract` is on your `PATH`:

```powershell
winget install --id UB-Mannheim.TesseractOCR --exact   # Windows
```

```bash
brew install tesseract         # macOS
sudo apt install tesseract-ocr # Debian / Ubuntu
```

> **Windows-only setup note:** In `ocr.py`, if `tesseract` is not found on `PATH`, the script checks the default Windows path `C:\Program Files\Tesseract-OCR\tesseract.exe`. `generate_data.py` tries `arial.ttf` (Windows), then `DejaVuSans.ttf` (Linux), then Pillow's default font.

## Run

With the virtual environment active, run these commands in order from the project root:

```powershell
python generate_data.py
python ocr.py
python train.py
python extract.py
python web_app.py
```

Open `http://127.0.0.1:8511` in your browser.
- Upload a fake scan from `data/` or `samples/` (or a renamed copy to force live Tesseract OCR).
- Review the predicted class, OCR text, extracted fields, and any warning flags, then click **Save reviewed order**.
- Adjust **Alert after (minutes)** (default: `1`, range `1–120`) to test overdue scheduling alerts.
- Click **Mark scheduled** to record `scheduled_at` in SQLite and clear the alert.
- A plain health endpoint is available at `http://127.0.0.1:8511/health`.

## Verified Measured Results

All numbers below were measured directly by running the full pipeline in a fresh Python 3.12 virtual environment with Tesseract `5.4.0.20240606` on the 200 synthetic images (`SEED = 42`). They reflect this controlled synthetic dataset only — **not** real-world clinical OCR or classification accuracy.

### OCR (`ocr.py`)

- **200 / 200** images produced non-empty text and word-confidence records.
- Overall mean word confidence: **94.45** (range **86.83 – 96.05**).
  - Layout A (`n=68`, `--psm 6`): avg **95.66** (min **94.78**, max **96.05**)
  - Layout B (`n=68`, `--psm 11`): avg **94.88** (min **87.33**, max **96.00**)
  - Layout C (`n=64`, `--psm 11`): avg **92.71** (min **86.83**, max **95.94**)

### Document Classification (`train.py`)

- Split: **136** training documents (layouts A and B), **64** held-out test documents (layout C; 16 per class).
- Model: NumPy TF-IDF (unigrams + bigrams) + softmax multinomial logistic regression (`lr=0.15`, `500` steps, L2 `0.001`).
- Overall test accuracy: **1.000 (64/64)**.

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `lab_order` | 1.000 | 1.000 | 1.000 | 16 |
| `lab_report` | 1.000 | 1.000 | 1.000 | 16 |
| `invoice` | 1.000 | 1.000 | 1.000 | 16 |
| `other` | 1.000 | 1.000 | 1.000 | 16 |

Confusion matrix (rows = true, columns = predicted: `lab_order`, `lab_report`, `invoice`, `other`):

```text
[[16  0  0  0]
 [ 0 16  0  0]
 [ 0  0 16  0]
 [ 0  0  0 16]]
```

### Field Extraction (`extract.py`)

Exact-match accuracy on held-out **layout C `lab_order` (`n=16`)**:

| Field | Exact Match | Non-Empty Truth Match |
| --- | ---: | ---: |
| `patient_name` | 16/16 (100.0%) | 16/16 |
| `date_of_birth` | 16/16 (100.0%) | 10/10 |
| `test_name` | 16/16 (100.0%) | 16/16 |
| `doctor_name` | 16/16 (100.0%) | 12/12 |
| `document_date` | 16/16 (100.0%) | 16/16 |

Flags triggered on layout C `lab_order`: `date_of_birth:missing` (6), `doctor_name:missing` (4).

Across **all 50 `lab_order` documents (layouts A, B, and C)**, OCR reading-order errors appear in the bordered two-column **layout B**:

| Layout | `n` | `patient_name` | `date_of_birth` | `test_name` | `doctor_name` | `document_date` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 17 | 17/17 | 17/17 | 17/17 | 17/17 | 17/17 |
| B | 17 | 12/17 | 15/17 | 17/17 | 14/17 | 16/17 |
| C | 16 | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 |
| **All** | **50** | **45/50 (90.0%)** | **48/50 (96.0%)** | **50/50 (100.0%)** | **47/50 (94.0%)** | **49/50 (98.0%)** |

**Error analysis (11 field misses, all in layout B):** With `--psm 11` sparse-text mode on bordered table rows, Tesseract occasionally reads the right-hand value *before* the left-hand label (e.g., `2024-02-26 Order Date`, `Jordan Patel Patient`, `Dr. Samira Cole Ordering Clinician`). Because the regex rules expect `Label Value` order, they miss those values or capture adjacent label text (`Date of`).

### Web App Verification (`web_app.py`)

Verified locally against `http://127.0.0.1:8511`:
- `GET /health` returned `200 ok`; `GET /` rendered the app; `GET /favicon.ico` returned `204`; unknown routes returned `404`.
- Cached upload (`lab_order_003_C.png`) and live Tesseract upload (renamed copy `live_test_order.png`) both classified as `lab_order (64.6%)` and extracted `Jordan Reed` / `Urinalysis`.
- Non-order upload (`invoice_001_A.png`) classified as `invoice (76.8%)` and showed the non-lab-order warning banner.
- `POST /save` persisted the reviewed order to `data/orders.sqlite3` (`status='unscheduled'`, `ocr_confidence=95.2`).
- Backdating `created_at` by 3 minutes triggered `Scheduling alert:` at `/?minutes=1` and hid it at `/?minutes=5`.
- `POST /schedule` updated `status='scheduled'`, recorded `scheduled_at`, and cleared the alert.
- Malformed uploads and non-numeric schedule IDs returned `400`.

## Sample Synthetic Documents

| Lab Order (Layout A) | Lab Order (Layout B) |
| :---: | :---: |
| ![Fake Lab Order Layout A](samples/lab_order_layout_A.png) | ![Fake Lab Order Layout B](samples/lab_order_layout_B.png) |

| Lab Order (Layout C) | Invoice (Layout A) |
| :---: | :---: |
| ![Fake Lab Order Layout C](samples/lab_order_layout_C.png) | ![Fake Invoice Layout A](samples/invoice_layout_A.png) |

*Web UI screenshot placeholder:* `docs/screenshot_web_app.png` (run `python web_app.py` and capture `http://127.0.0.1:8511` after uploading a sample order).

## Leakage and Easiness Warning

The `1.000` classifier score and `16/16` layout C extraction score should **not** be read as real-world performance:
- **Template & vocabulary easiness:** All 200 images come from a small fixed vocabulary (8 first names, 8 last names, 4 doctors, 5 tests, 3 titles per class). Class-specific titles and field labels strongly signal each document class.
- **Controlled OCR hint:** `ocr.py` uses the dataset's `layout` column to select Tesseract `--psm 6` for layout A and `--psm 11` for layouts B/C. Live uploads always use `--psm 11`.
- **Empty-equals-empty counting:** Because `generate_data.py` omits `date_of_birth` or `doctor_name` ~20% of the time in `lab_order`, exact-match accuracy counts matching blanks as correct (`10/10` and `12/12` non-empty truth on layout C; `39/41` and `35/38` across all 50 lab orders).

## Limitations

- Small held-out test set (64 total documents, 16 `lab_order` documents in layout C).
- Handwriting, skewed real-world scans, multi-page PDFs, shadows, stamps, and fax artifacts are not modeled.
- Tesseract word confidence scores are raw OCR heuristics, not calibrated field-level correctness probabilities.
- `web_app.py` keeps the pre-edit review flags when saving a form; it does not recompute word-level confidence flags after manual text edits (unlike `app.py`).
- Single-process `HTTPServer` + SQLite + a 1-minute polling alert are local demo mechanics, not a production queue, auth system, or notification service.
- `joblib.load` uses pickle internally and should only load locally generated model files.

## Interview Explanation

> *"OrderSentry is a small, synthetic-data prototype showing how scanned lab orders can be triaged before they stall unscheduled. I built a reproducible Python pipeline that generates 200 noisy fake scans across four classes and three layouts, runs Tesseract OCR with word confidences, trains a NumPy TF-IDF + softmax classifier on layouts A/B evaluated on held-out layout C, and extracts key fields with regex rules and missing/invalid/low-confidence flags. I wrapped it in a zero-framework plain-HTML/SQLite review app so a human confirms every order and tracks overdue scheduling alerts. I also audited the failure modes: the 100% layout C score is inflated by small synthetic templates, while bordered table rows in layout B caused 11 real reading-order misses across all 50 lab orders."*

## Portfolio Summary

- **Project Name:** OrderSentry — Fake-Data Healthcare Order Intake Prototype
- **Summary:** End-to-end document intake demo that turns synthetic scanned clinic documents into classified, extracted, human-reviewed lab orders tracked in a local scheduling queue with overdue alerts. Built with Python, Tesseract OCR, a NumPy TF-IDF + softmax classifier, regex validation flags, SQLite, and a plain HTML/HTTP web server.
- **Main Contribution:** Built the synthetic data generator, OCR preprocessing pipeline, from-scratch NumPy classifier, field-extraction validation/flagging layer, local review web app, and honest cross-layout error analysis.
- **Key Technologies:** Python, Tesseract OCR (`pytesseract`), Pillow, NumPy, `joblib`, SQLite, HTML/CSS, Python `http.server`
- **Result & Limitation:** Verified end-to-end on 200 synthetic scans (64/64 classification accuracy and 16/16 layout C exact-match extraction; 45/50 `patient_name` across all layouts due to 11 layout B OCR reading-order misses). Uses fake template-generated data only and requires human review; not suitable for real patient data or clinical use.

## Tools Used

- **Runtime:** Python 3.12, Tesseract OCR 5.4, Pillow, NumPy, `pytesseract`, `joblib`, SQLite (no generative AI runs inside the prototype at runtime).
- **Development assistance:** GitHub Copilot assisted with initial code drafting and debugging; Antigravity assisted with cleanup, bug fixes, end-to-end verification, and documentation.
