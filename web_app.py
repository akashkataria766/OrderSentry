import csv
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import joblib

from extract import FIELDS, confidence_for_value, extract_fields, find_flags
from train import softmax, vectorize


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DATABASE_PATH = DATA_DIR / "orders.sqlite3"
OCR_PATH = DATA_DIR / "ocr_results.csv"
MODEL_PATH = ROOT_DIR / "models" / "document_classifier.joblib"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@contextmanager
def connect_database():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def initialize_database():
    with connect_database() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                patient_name TEXT,
                date_of_birth TEXT,
                test_name TEXT,
                doctor_name TEXT,
                document_date TEXT,
                flags TEXT NOT NULL,
                ocr_text TEXT NOT NULL,
                ocr_confidence REAL,
                status TEXT NOT NULL DEFAULT 'unscheduled',
                created_at TEXT NOT NULL,
                scheduled_at TEXT
            )"""
        )


def read_cached_ocr(filename):
    if not OCR_PATH.exists():
        return None, None
    with OCR_PATH.open("r", newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            if Path(row["filename"]).name == filename:
                words = json.loads(row["word_confidences"] or "[]")
                return row["text"], words
    return None, None


def live_ocr(filename, file_bytes):
    from ocr import get_pytesseract, preprocess_image

    pytesseract = get_pytesseract()
    image = preprocess_image(BytesIO(file_bytes))
    data = pytesseract.image_to_data(
        image,
        output_type=pytesseract.Output.DICT,
        config="--psm 11",
    )
    words = []
    for text, confidence in zip(data["text"], data["conf"]):
        text = text.strip()
        try:
            confidence = float(confidence)
        except ValueError:
            continue
        if text and confidence >= 0:
            words.append({"word": text, "confidence": round(confidence, 2)})
    return " ".join(word["word"] for word in words), words


def classify(text, model):
    vector = vectorize(text, model["word_to_index"], model["idf"])
    probabilities = softmax(vector @ model["weights"] + model["bias"])
    index = int(probabilities.argmax())
    return model["classes"][index], float(probabilities[index])


def page(title, body):
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(title)} - OrderSentry</title>
<style>
:root{{--ink:#20242b;--panel:#f6f7f8;--line:#d8dde3;--red:#b42318;--blue:#2457a6}}
*{{box-sizing:border-box}} body{{margin:0;font-family:Arial,sans-serif;color:var(--ink);background:#eef1f4}}
header{{background:#111827;color:white;padding:18px 28px}} header h1{{margin:0;font-size:24px}}
main{{max-width:980px;margin:24px auto;padding:0 20px 40px}}
.card{{background:white;border:1px solid var(--line);border-radius:8px;padding:18px;margin:12px 0}}
label{{display:block;font-weight:bold;margin-top:10px}} input[type=text],input[type=number]{{width:100%;padding:9px;border:1px solid var(--line);border-radius:5px}}
button,.button{{border:0;border-radius:5px;background:var(--blue);color:white;padding:9px 14px;text-decoration:none;display:inline-block;cursor:pointer;margin-top:12px}}
button.secondary{{background:#5c6673}} .warning{{border-left:4px solid #e5a000;padding:10px;background:#fff8df}} .error{{border-left:4px solid var(--red);padding:10px;background:#fff0ee}}
pre{{white-space:pre-wrap;background:var(--panel);padding:12px;border-radius:5px;max-height:260px;overflow:auto}}
.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px 16px}} @media(max-width:700px){{.grid{{grid-template-columns:1fr}}}}
small{{color:#667085}}
</style></head><body><header><h1>OrderSentry</h1></header><main>{body}<footer><small>Fake-data prototype · Human review required · Not for real patient information</small></footer></main></body></html>"""


def safe_filename(raw_name):
    cleaned = raw_name.replace("\x00", "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    return cleaned


def read_multipart(handler):
    content_type = handler.headers.get("Content-Type", "")
    boundary = ""
    if "boundary=" in content_type:
        boundary = content_type.split("boundary=", 1)[1].split(";", 1)[0].strip().strip('"')
    try:
        length = int(handler.headers.get("Content-Length", "0") or "0")
    except ValueError:
        return {}, "", b"", "Invalid Content-Length header."
    if length < 0 or length > MAX_UPLOAD_BYTES:
        return {}, "", b"", f"Upload too large (limit: {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."

    body = handler.rfile.read(length)
    fields = {}
    file_name = ""
    file_bytes = b""
    if not boundary:
        return fields, file_name, file_bytes, ""

    marker = ("--" + boundary).encode("utf-8")
    for segment in body.split(marker):
        if not segment or segment in (b"--\r\n", b"--"):
            continue
        if segment.startswith(b"\r\n"):
            segment = segment[2:]
        if b"\r\n\r\n" not in segment:
            continue
        header_block, payload = segment.split(b"\r\n\r\n", 1)
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        header_text = header_block.decode("utf-8", "replace")
        name_match = re.search(r'name="([^"]+)"', header_text)
        filename_match = re.search(r'filename="([^"]*)"', header_text)
        if filename_match and filename_match.group(1):
            file_name = safe_filename(filename_match.group(1))
            file_bytes = payload
        elif name_match:
            fields[name_match.group(1)] = payload.decode("utf-8", "replace")
    return fields, file_name, file_bytes, ""


def parse_content_length(headers):
    try:
        length = int(headers.get("Content-Length", "0") or "0")
    except ValueError:
        return None
    if length < 0 or length > MAX_UPLOAD_BYTES:
        return None
    return length


class OrderSentryHandler(BaseHTTPRequestHandler):
    def send_html(self, html, status=200):
        data = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed_url = urlsplit(self.path)
        if parsed_url.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if parsed_url.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if parsed_url.path not in ("/", "/index.html"):
            self.send_html(page("Not found", '<div class="error">Page not found.</div>'), 404)
            return

        try:
            query = parse_qs(parsed_url.query)
            try:
                alert_minutes = max(1, min(120, int(query.get("minutes", ["1"])[0])))
            except ValueError:
                alert_minutes = 1

            with connect_database() as connection:
                orders = connection.execute("SELECT * FROM orders ORDER BY id DESC").fetchall()

            upload = """<div class="card"><h2>Upload fake document</h2>
<form method="post" action="/upload" enctype="multipart/form-data">
<label>Scanned PNG, JPG, or TIF</label><input type="file" name="document" accept="image/png,image/jpeg,image/tiff" required>
<button type="submit">Read and classify</button></form></div>"""

            queue = ""
            now = datetime.now(timezone.utc)
            if not orders:
                queue = '<div class="card"><h2>Order queue</h2><small>No orders yet.</small></div>'
            else:
                items = []
                for order in orders:
                    created = datetime.fromisoformat(order["created_at"])
                    age = (now - created).total_seconds() / 60
                    alert = ""
                    if order["status"] == "unscheduled" and age >= alert_minutes:
                        alert = f'<div class="error"><b>Scheduling alert:</b> unscheduled for {age:.1f} minutes.</div>'
                    elif order["status"] == "unscheduled":
                        alert = f'<small>Unscheduled for {age:.1f} minutes.</small>'
                    flags_html = (
                        f'<div class="warning"><b>Review flags:</b> {escape(order["flags"].replace(";", " · "))}</div>'
                        if order["flags"]
                        else ""
                    )
                    action = ""
                    if order["status"] == "unscheduled":
                        action = f'<form method="post" action="/schedule"><input type="hidden" name="id" value="{order["id"]}"><button type="submit">Mark scheduled</button></form>'
                    items.append(f'<div class="card"><b>Order #{order["id"]}</b> · {escape(order["filename"])} · {escape(order["status"])}<br>{escape(order["patient_name"] or "Unknown patient")} · {escape(order["test_name"] or "Unknown test")}{flags_html}{alert}{action}</div>')
                queue = '<h2>Order queue</h2>' + "".join(items)

            threshold = f"""<div class="card"><h2>Scheduling alert</h2>
<form method="get" action="/"><label>Alert after (minutes)</label>
<input type="number" name="minutes" min="1" max="120" value="{alert_minutes}">
<button type="submit">Apply threshold</button></form></div>"""
            body = threshold + upload + queue
            self.send_html(page("OrderSentry", body))
        except Exception as error:
            self.send_html(page("Error", f'<div class="error"><b>Startup error:</b> {escape(str(error))}</div>'), 500)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path == "/schedule":
            length = parse_content_length(self.headers)
            if length is None:
                self.send_html(page("Request error", '<div class="error">Invalid request size.</div>'), 400)
                return
            fields = parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
            order_id = fields.get("id", [""])[0]
            try:
                numeric_id = int(order_id)
            except ValueError:
                self.send_html(page("Request error", '<div class="error">Invalid order ID.</div>'), 400)
                return
            with connect_database() as connection:
                connection.execute(
                    "UPDATE orders SET status=?, scheduled_at=? WHERE id=?",
                    ("scheduled", datetime.now(timezone.utc).isoformat(), numeric_id),
                )
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()
            return

        if path == "/save":
            content_type = self.headers.get("Content-Type", "")
            if content_type.startswith("application/x-www-form-urlencoded"):
                length = parse_content_length(self.headers)
                if length is None:
                    self.send_html(page("Request error", '<div class="error">Invalid request size.</div>'), 400)
                    return
                parsed = parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
                fields = {name: values[0] if values else "" for name, values in parsed.items()}
            else:
                fields, _, _, parse_error = read_multipart(self)
                if parse_error:
                    self.send_html(page("Upload error", f'<div class="error">{escape(parse_error)}</div>'), 400)
                    return

            raw_conf = fields.get("ocr_confidence", "").strip()
            try:
                ocr_confidence = float(raw_conf) if raw_conf else None
            except ValueError:
                ocr_confidence = None

            flags = fields.get("flags", "")
            with connect_database() as connection:
                connection.execute(
                    """INSERT INTO orders (
                        filename,patient_name,date_of_birth,test_name,doctor_name,document_date,
                        flags,ocr_text,ocr_confidence,created_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        fields.get("filename", ""),
                        fields.get("patient_name", ""),
                        fields.get("date_of_birth", ""),
                        fields.get("test_name", ""),
                        fields.get("doctor_name", ""),
                        fields.get("document_date", ""),
                        flags,
                        fields.get("ocr_text", ""),
                        ocr_confidence,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()
            return

        if path == "/upload":
            _, filename, file_bytes, parse_error = read_multipart(self)
            if parse_error:
                self.send_html(page("Upload error", f'<div class="error">{escape(parse_error)}</div>'), 400)
                return
            if not filename:
                self.send_html(page("Upload error", '<div class="error">No file received.</div>'), 400)
                return
            if not MODEL_PATH.exists():
                self.send_html(
                    page("Model missing", '<div class="error">Classifier model is missing. Run <code>python train.py</code> first.</div>'),
                    500,
                )
                return

            try:
                text, words = read_cached_ocr(filename)
                if text is None:
                    if not file_bytes:
                        self.send_html(page("Upload error", '<div class="error">Uploaded file is empty.</div>'), 400)
                        return
                    text, words = live_ocr(filename, file_bytes)
            except (Exception, SystemExit) as error:
                self.send_html(
                    page("OCR error", f'<div class="error"><b>Could not read this image:</b> {escape(str(error))}</div>'),
                    500,
                )
                return

            if not text.strip():
                self.send_html(
                    page(
                        "No text recognized",
                        '<div class="warning">No text was recognized in this image. Try a clearer scan.</div>'
                        '<a class="button secondary" href="/">Back to queue</a>',
                    ),
                    200,
                )
                return

            model = joblib.load(MODEL_PATH)
            predicted_class, confidence = classify(text, model)
            fields = extract_fields(text) if predicted_class == "lab_order" else {}
            for field in FIELDS:
                fields.setdefault(field, "")
            confidences = {field: confidence_for_value(fields[field], words) for field in FIELDS}
            flags = find_flags(fields, confidences) if predicted_class == "lab_order" else []

            mean_confidence = round(sum(word["confidence"] for word in words) / len(words), 2) if words else ""
            field_inputs = "".join(
                f'<label>{escape(field.replace("_", " ").title())}</label><input type="text" name="{field}" value="{escape(fields[field])}">'
                for field in FIELDS
            )
            non_order_note = (
                f'<div class="warning">This document was classified as <b>{escape(predicted_class)}</b>, not a lab order. Verify before saving to the queue.</div>'
                if predicted_class != "lab_order"
                else ""
            )
            warning = f'<div class="warning"><b>Review flags:</b> {escape(" · ".join(flags))}</div>' if flags else ""
            body = f"""<div class="card"><h2>Document review</h2>
<p><b>Classification:</b> {escape(predicted_class)} ({confidence:.1%})</p>{non_order_note}{warning}
<details><summary>Recognized text</summary><pre>{escape(text)}</pre></details>
<form method="post" action="/save"><input type="hidden" name="filename" value="{escape(filename)}"><input type="hidden" name="flags" value="{escape(";".join(flags))}"><input type="hidden" name="ocr_text" value="{escape(text)}"><input type="hidden" name="ocr_confidence" value="{escape(str(mean_confidence))}">
<div class="grid">{field_inputs}</div><button type="submit">Save reviewed order</button> <a class="button secondary" href="/">Cancel</a></form>
</div>"""
            self.send_html(page("Document review", body))
            return

        self.send_html(page("Not found", '<div class="error">Unknown action.</div>'), 404)

    def log_message(self, format, *args):
        print(format % args)


def main():
    initialize_database()
    server = HTTPServer(("127.0.0.1", 8511), OrderSentryHandler)
    print("OrderSentry running at http://127.0.0.1:8511")
    server.serve_forever()


if __name__ == "__main__":
    main()
