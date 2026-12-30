import csv
import random
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


SEED = 42
IMAGE_SIZE = (1000, 760)
CLASSES = ("lab_order", "lab_report", "invoice", "other")
FIRST_NAMES = ("Avery", "Jordan", "Morgan", "Riley", "Casey", "Taylor", "Quinn", "Jamie")
LAST_NAMES = ("Reed", "Patel", "Brooks", "Nguyen", "Carter", "Rivera", "Kim", "Foster")
DOCTORS = ("Dr. Ellis Park", "Dr. Samira Cole", "Dr. Rowan Bell", "Dr. Devon Shah")
TESTS = ("CBC", "Basic Metabolic Panel", "Lipid Panel", "Thyroid Panel", "Urinalysis")

CSV_FIELDS = (
    "filename",
    "document_class",
    "layout",
    "patient_name",
    "date_of_birth",
    "doctor_name",
    "document_date",
    "test_name",
    "invoice_number",
    "amount",
)


def random_date(start_year=2023, end_year=2025):
    start = date(start_year, 1, 1)
    days = (date(end_year, 12, 31) - start).days
    return (start + timedelta(days=random.randint(0, days))).isoformat()


def fake_name():
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"


def load_font(size):
    # Try Windows (Arial) first, then common Linux (DejaVuSans), then PIL fallback.
    for font_name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def make_document(document_class):
    patient = fake_name()
    dob = random_date(1940, 2010)
    doctor = random.choice(DOCTORS)
    document_date = random_date()
    test = random.choice(TESTS)
    invoice_number = f"INV-{random.randint(10000, 99999)}"
    amount = f"${random.randint(25, 450)}.{random.randint(0, 99):02d}"

    if document_class == "lab_order":
        title = random.choice(("Laboratory Test Request", "Lab Order", "Diagnostic Order"))
        fields = {
            "Patient": patient,
            "Date of Birth": "" if random.random() < 0.2 else dob,
            "Ordering Clinician": "" if random.random() < 0.2 else doctor,
            "Order Date": document_date,
            "Requested Test": test,
            "Instructions": random.choice(("Routine", "Fasting", "Collect this week")),
        }
        true_values = (patient, fields["Date of Birth"], fields["Ordering Clinician"], document_date, test, "", "")
    elif document_class == "lab_report":
        title = random.choice(("Laboratory Results", "Diagnostic Test Report", "Test Result Summary"))
        fields = {
            "Patient": patient,
            "Date of Birth": dob,
            "Reporting Clinician": doctor,
            "Report Date": document_date,
            "Test": test,
            "Result": random.choice(("Within expected range", "See attached values", "Review required")),
        }
        true_values = (patient, dob, doctor, document_date, test, "", "")
    elif document_class == "invoice":
        title = random.choice(("Laboratory Invoice", "Statement for Services", "Diagnostic Billing"))
        fields = {
            "Billed To": patient,
            "Service Date": document_date,
            "Invoice Number": invoice_number,
            "Service": test,
            "Amount Due": amount,
            "Payee": random.choice(("Northside Diagnostics", "Clearview Lab Services", "Pine Health Testing")),
        }
        true_values = (patient, "", "", document_date, test, invoice_number, amount)
    else:
        title = random.choice(("Clinic Visit Summary", "Patient Information Sheet", "Referral Note"))
        fields = {
            "Patient": patient,
            "Document Date": document_date,
            "Department": random.choice(("Family Medicine", "Cardiology", "Outpatient Care")),
            "Reference": f"REF-{random.randint(1000, 9999)}",
            "Note": random.choice(("Follow-up requested", "Keep for your records", "Appointment information")),
        }
        true_values = (patient, "", "", document_date, "", "", "")

    row = dict(zip(CSV_FIELDS[3:], true_values))
    return title, fields, row


def draw_document(title, fields, layout):
    image = Image.new("RGB", IMAGE_SIZE, "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(34)
    label_font = load_font(22)
    value_font = load_font(22)

    if layout == "A":
        draw.text((60, 55), title, fill="black", font=title_font)
        y = 145
        for label, value in fields.items():
            if value:
                draw.text((70, y), f"{label}: {value}", fill="black", font=label_font)
                y += 76
    elif layout == "B":
        draw.rectangle((40, 35, 960, 120), fill="#e5e5e5", outline="black", width=2)
        draw.text((65, 58), title, fill="black", font=title_font)
        y = 150
        for index, (label, value) in enumerate(fields.items()):
            if value:
                draw.rectangle((55, y, 945, y + 62), fill="#f3f3f3" if index % 2 == 0 else "white", outline="#888888")
                draw.text((75, y + 16), label, fill="black", font=label_font)
                draw.text((390, y + 16), value, fill="black", font=value_font)
                y += 72
    else:
        draw.text((60, 55), title, fill="black", font=title_font)
        draw.line((60, 115, 940, 115), fill="black", width=3)
        visible_fields = [(label, value) for label, value in fields.items() if value]
        for index, (label, value) in enumerate(visible_fields):
            column = index % 2
            row = index // 2
            x = 70 + column * 450
            y = 155 + row * 150
            draw.rectangle((x, y, x + 410, y + 112), outline="#777777", width=2)
            draw.text((x + 14, y + 40), f"{label}: {value}", fill="black", font=load_font(17))

    return image


def add_scan_effects(image):
    image = image.rotate(random.uniform(-1.5, 1.5), resample=Image.Resampling.BICUBIC, fillcolor="white")
    image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 0.7)))

    noise = Image.new("L", (100, 76))
    noise.putdata([random.randint(0, 255) for _ in range(100 * 76)])
    noise = noise.resize(image.size, Image.Resampling.BILINEAR).convert("RGB")
    return Image.blend(image, noise, 0.035)


def generate_dataset():
    random.seed(SEED)
    data_dir = Path(__file__).resolve().parent / "data"
    labels_path = data_dir / "labels.csv"
    rows = []

    for document_class in CLASSES:
        class_dir = data_dir / document_class
        class_dir.mkdir(parents=True, exist_ok=True)

        for index in range(50):
            layout = "ABC"[index % 3]
            filename = f"{document_class}_{index + 1:03d}_{layout}.png"
            title, fields, row = make_document(document_class)
            image = add_scan_effects(draw_document(title, fields, layout))
            image.save(class_dir / filename)
            rows.append({"filename": f"{document_class}/{filename}", "document_class": document_class, "layout": layout, **row})

    with labels_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Created {len(rows)} images and labels in {data_dir}")


if __name__ == "__main__":
    generate_dataset()