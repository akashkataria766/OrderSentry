import csv
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
OCR_PATH = ROOT_DIR / "data" / "ocr_results.csv"
MODEL_PATH = ROOT_DIR / "models" / "document_classifier.joblib"
CLASSES = ("lab_order", "lab_report", "invoice", "other")


def tokens(text):
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return words + [f"{words[index]}_{words[index + 1]}" for index in range(len(words) - 1)]


def fit_vectorizer(texts):
    document_counts = Counter()
    for text in texts:
        document_counts.update(set(tokens(text)))
    vocabulary = sorted(document_counts)
    word_to_index = {word: index for index, word in enumerate(vocabulary)}
    idf = np.array([np.log((1 + len(texts)) / (1 + document_counts[word])) + 1 for word in vocabulary])
    return word_to_index, idf


def vectorize(text, word_to_index, idf):
    counts = Counter(tokens(text))
    vector = np.zeros(len(word_to_index), dtype=np.float64)
    for word, count in counts.items():
        if word in word_to_index:
            index = word_to_index[word]
            vector[index] = count * idf[index]
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def softmax(values):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values - np.max(values)
        probabilities = np.exp(values)
        return probabilities / np.sum(probabilities)
    values = values - np.max(values, axis=1, keepdims=True)
    probabilities = np.exp(values)
    return probabilities / np.sum(probabilities, axis=1, keepdims=True)


def train_model():
    if not OCR_PATH.exists():
        raise SystemExit("OCR results are missing. Run ocr.py first.")

    with OCR_PATH.open("r", newline="", encoding="utf-8") as csv_file:
        documents = [row for row in csv.DictReader(csv_file) if str(row.get("text", "")).strip()]

    training = [row for row in documents if row["layout"] in ("A", "B")]
    testing = [row for row in documents if row["layout"] == "C"]
    if not training or not testing:
        raise SystemExit("Need non-empty A/B training rows and C test rows in the OCR CSV.")

    training_text = [row["text"] for row in training]
    testing_text = [row["text"] for row in testing]
    word_to_index, idf = fit_vectorizer(training_text)
    training_matrix = np.vstack([vectorize(text, word_to_index, idf) for text in training_text])
    testing_matrix = np.vstack([vectorize(text, word_to_index, idf) for text in testing_text])

    class_to_index = {name: index for index, name in enumerate(CLASSES)}
    targets = np.array([class_to_index[row["document_class"]] for row in training])
    target_matrix = np.eye(len(CLASSES))[targets]

    weights = np.zeros((training_matrix.shape[1], len(CLASSES)), dtype=np.float64)
    bias = np.zeros(len(CLASSES), dtype=np.float64)
    learning_rate = 0.15
    for _ in range(500):
        probabilities = softmax(training_matrix @ weights + bias)
        error = probabilities - target_matrix
        weights -= learning_rate * (training_matrix.T @ error / len(training_matrix) + 0.001 * weights)
        bias -= learning_rate * np.mean(error, axis=0)

    test_probabilities = softmax(testing_matrix @ weights + bias)
    predictions = [CLASSES[index] for index in np.argmax(test_probabilities, axis=1)]
    true_labels = [row["document_class"] for row in testing]

    print(f"Training documents: {len(training)} (layouts A and B)")
    print(f"Test documents: {len(testing)} (layout C)")
    overall_accuracy = sum(
        actual == predicted for actual, predicted in zip(true_labels, predictions)
    ) / len(true_labels)
    print(f"Overall test accuracy: {overall_accuracy:.3f} ({sum(a == p for a, p in zip(true_labels, predictions))}/{len(true_labels)})")
    print("\nPrecision, recall, and F1 by class:")
    for name in CLASSES:
        true_positive = sum(actual == name and predicted == name for actual, predicted in zip(true_labels, predictions))
        predicted_count = sum(predicted == name for predicted in predictions)
        actual_count = sum(actual == name for actual in true_labels)
        precision = true_positive / predicted_count if predicted_count else 0
        recall = true_positive / actual_count if actual_count else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        print(f"{name}: precision={precision:.3f} recall={recall:.3f} f1={f1:.3f}")

    print("Confusion matrix (rows=true, columns=predicted):")
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for actual, predicted in zip(true_labels, predictions):
        matrix[class_to_index[actual], class_to_index[predicted]] += 1
    print(matrix)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model_type": "numpy_tfidf_softmax",
        "word_to_index": word_to_index,
        "idf": idf,
        "weights": weights,
        "bias": bias,
        "classes": list(CLASSES),
    }, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()