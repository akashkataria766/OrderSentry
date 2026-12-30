"""Alternate Streamlit demo for OrderSentry (optional; primary launcher is web_app.py)."""

import csv
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import joblib
import streamlit as st

from extract import FIELDS, confidence_for_value, extract_fields, find_flags
from ocr import get_pytesseract, preprocess_image


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DATABASE_PATH = DATA_DIR / "orders.sqlite3"
MODEL_PATH = ROOT_DIR / "models" / "document_classifier.joblib"


@contextmanager
def connect_database():
    DATA_DIR.mkdir(exist_ok=True)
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


def recognize_upload(uploaded_file, pytesseract):
    ocr_path = DATA_DIR / "ocr_results.csv"
    if ocr_path.exists():
        with ocr_path.open("r", newline="", encoding="utf-8") as csv_file:
            for row in csv.DictReader(csv_file):
                if Path(row["filename"]).name == uploaded_file.name:
                    words = json.loads(row["word_confidences"] or "[]")
                    return row["text"], words

    image = preprocess_image(BytesIO(uploaded_file.getvalue()))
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


def save_order(review, corrected_fields, flags):
    with connect_database() as connection:
        connection.execute(
            """INSERT INTO orders (
                filename, patient_name, date_of_birth, test_name, doctor_name,
                document_date, flags, ocr_text, ocr_confidence, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                review["filename"],
                corrected_fields["patient_name"],
                corrected_fields["date_of_birth"],
                corrected_fields["test_name"],
                corrected_fields["doctor_name"],
                corrected_fields["document_date"],
                ";".join(flags),
                review["text"],
                review["mean_confidence"],
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def show_queue(alert_minutes):
    st.subheader("Order queue")
    with connect_database() as connection:
        orders = connection.execute("SELECT * FROM orders ORDER BY id DESC").fetchall()

    if not orders:
        st.caption("No orders in the demo queue yet.")
        return

    now = datetime.now(timezone.utc)
    for order in orders:
        created_at = datetime.fromisoformat(order["created_at"])
        age_minutes = (now - created_at).total_seconds() / 60
        with st.container(border=True):
            st.markdown(f"**Order #{order['id']}** · {order['filename']} · {order['status']}")
            st.write(
                f"{order['patient_name'] or 'Patient not identified'} · "
                f"{order['test_name'] or 'Test not identified'} · "
                f"{order['document_date'] or 'Date not identified'}"
            )
            if order["status"] == "unscheduled" and age_minutes >= alert_minutes:
                st.error(f"Scheduling alert: unscheduled for {age_minutes:.1f} minutes.")
            elif order["status"] == "unscheduled":
                st.caption(f"Unscheduled for {age_minutes:.1f} minutes.")
            if order["flags"]:
                st.warning(f"Review flags: {order['flags']}")
            if order["status"] == "unscheduled":
                if st.button("Mark scheduled", key=f"schedule-{order['id']}"):
                    with connect_database() as connection:
                        connection.execute(
                            "UPDATE orders SET status = ?, scheduled_at = ? WHERE id = ?",
                            ("scheduled", now.isoformat(), order["id"]),
                        )
                    st.rerun()


def main():
    st.set_page_config(page_title="OrderSentry Demo", layout="wide")
    initialize_database()
    st.title("OrderSentry")
    st.caption("Fake-data prototype · Human review required · Not for real patient information")

    alert_minutes = st.sidebar.number_input(
        "Alert after (minutes)", min_value=1, max_value=120, value=1, step=1
    )
    st.sidebar.caption("Short threshold for the scheduling-alert demo.")

    uploaded_file = st.file_uploader(
        "Upload a fake scanned document",
        type=("png", "jpg", "jpeg", "tif", "tiff"),
    )
    if uploaded_file and st.button("Read and classify"):
        if not MODEL_PATH.exists():
            st.error("Classifier model is missing. Run `python train.py` first.")
            st.stop()

        try:
            model = joblib.load(MODEL_PATH)
            pytesseract = get_pytesseract()
            text, words = recognize_upload(uploaded_file, pytesseract)
        except Exception as error:
            st.error(f"Could not read this image: {error}")
            st.stop()

        if not text:
            st.warning("No text was recognized. Try a clearer scan.")
        else:
            if isinstance(model, dict) and model.get("model_type") == "numpy_tfidf_softmax":
                from train import softmax, vectorize

                word_to_index = model["word_to_index"]
                vector = vectorize(text, word_to_index, model["idf"])
                probabilities = softmax(vector @ model["weights"] + model["bias"])
                predicted_class = model["classes"][int(probabilities.argmax())]
            else:
                probabilities = model.predict_proba([text])[0]
                predicted_class = model.classes_[probabilities.argmax()]
            fields = extract_fields(text) if predicted_class == "lab_order" else {}
            confidences = {
                field: confidence_for_value(fields[field], words) for field in fields
            }
            st.session_state.review = {
                "filename": uploaded_file.name,
                "text": text,
                "words": words,
                "mean_confidence": round(
                    sum(word["confidence"] for word in words) / len(words), 2
                ),
                "document_class": predicted_class,
                "class_confidence": float(probabilities.max()),
                "fields": fields,
                "field_confidences": confidences,
            }

    review = st.session_state.get("review")
    if review:
        st.subheader("Document review")
        st.write(
            f"Classification: **{review['document_class']}** "
            f"({review['class_confidence']:.0%} model confidence)"
        )
        with st.expander("Recognized text and word confidence"):
            st.text(review["text"])
            st.json(review["words"])

        if review["document_class"] != "lab_order":
            st.info("This document is not classified as a lab order, so it was not added to the order queue.")
        else:
            fields = review["fields"]
            confidences = review["field_confidences"]
            flags = find_flags(fields, confidences)
            if flags:
                st.warning(" · ".join(flags))

            with st.form("order-review"):
                corrected_fields = {}
                for field in FIELDS:
                    corrected_fields[field] = st.text_input(
                        field.replace("_", " ").title(), value=fields[field]
                    )
                save_clicked = st.form_submit_button("Save reviewed order")

            if save_clicked:
                corrected_confidences = {
                    field: confidence_for_value(corrected_fields[field], review["words"])
                    for field in FIELDS
                }
                corrected_flags = find_flags(corrected_fields, corrected_confidences)
                save_order(review, corrected_fields, corrected_flags)
                del st.session_state.review
                st.success("Order saved as unscheduled.")
                st.rerun()

    show_queue(alert_minutes)


if __name__ == "__main__":
    main()