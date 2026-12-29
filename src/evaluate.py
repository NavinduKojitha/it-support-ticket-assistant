"""Evaluate a trusted model archive on an independent, explicit held-out file."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from dataset import LABELS, file_sha256, load_partition, text_hash


def archive_member(archive, name):
    members = [m for m in archive.getmembers() if m.isfile() and m.name.removeprefix("./") == name]
    if len(members) != 1:
        raise ValueError(f"Expected exactly one {name} in model archive")
    return archive.extractfile(members[0])


def evaluate(model_path, data_path):
    # joblib is executable serialization: load only artifacts from our trusted build.
    with tarfile.open(model_path, "r:gz") as archive:
        with archive_member(archive, "metadata.json") as handle:
            metadata = json.load(handle)
        with archive_member(archive, "model-version.txt") as handle:
            version = handle.read().decode().strip()
        with archive_member(archive, "complaint_classifier.joblib") as handle:
            artifact_bytes = handle.read()
    if not version or version != metadata["modelVersion"] or metadata["labels"] != list(LABELS):
        raise ValueError("Model metadata does not match the release or label contract")
    if hashlib.sha256(artifact_bytes).hexdigest() != metadata["artifact_sha256"]:
        raise ValueError("Model artifact hash mismatch")
    rows = load_partition(data_path)
    if {text_hash(r["text"]) for r in rows} & set(metadata["development_text_hashes"]):
        raise ValueError("Evaluation text overlaps training or validation data")
    if {r["ticket_id"] for r in rows} & set(metadata["development_ticket_ids"]):
        raise ValueError("Evaluation IDs overlap training or validation data")
    model = joblib.load(io.BytesIO(artifact_bytes))
    if set(model.classes_) != set(LABELS):
        raise ValueError("Model must expose all four labels")
    labels = [r["label"] for r in rows]
    predictions = model.predict([r["text"] for r in rows])
    if not set(predictions).issubset(LABELS):
        raise ValueError("Model produced an unsupported label")
    report = classification_report(labels, predictions, labels=list(LABELS), output_dict=True, zero_division=0)
    return {
        "modelVersion": version, "evaluation_data_sha256": file_sha256(data_path),
        "test_count": len(rows), "labels": list(LABELS), "failure_demo": metadata["failure_demo"],
        "class_support": {label: int(report[label]["support"]) for label in LABELS},
        "multiclass_classification_metrics": {
            "accuracy": {"value": float(accuracy_score(labels, predictions))},
            "macro_recall": {"value": float(report["macro avg"]["recall"])},
        },
        "per_class": {label: report[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(labels, predictions, labels=list(LABELS)).tolist(),
        "predictions": [{"ticket_id": r["ticket_id"], "expected": r["label"], "predicted": str(p)} for r, p in zip(rows, predictions)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.model, args.data)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("modelVersion", "test_count", "multiclass_classification_metrics")}, indent=2))


if __name__ == "__main__":
    main()
