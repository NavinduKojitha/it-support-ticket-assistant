"""Fit training text only; select routing threshold using validation only."""
import argparse
import json
import os
import tarfile
from pathlib import Path

import joblib
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

from dataset import LABELS, assert_disjoint, file_sha256, load_partition, text_hash
from action import MINIMUM_ROUTING_SCORE

ROOT = Path(__file__).resolve().parents[1]


def select_routing_policy(labels, predictions, scores, target_precision=0.90, min_accepted=5, score_floor=MINIMUM_ROUTING_SCORE):
    """Maximise validation coverage subject to a score floor and precision criteria."""
    if not 0 <= target_precision <= 1 or min_accepted < 1 or not MINIMUM_ROUTING_SCORE <= score_floor <= 1:
        raise ValueError("Invalid routing selection criteria")
    candidates = []
    # Include the floor itself so an unused gap below the first eligible score
    # does not make the persisted threshold unnecessarily restrictive.
    for threshold in sorted({score_floor, *(float(s) for s in scores if s >= score_floor)}):
        accepted = [i for i, score in enumerate(scores) if score >= threshold]
        correct = sum(labels[i] == predictions[i] for i in accepted)
        if len(accepted) >= min_accepted and correct / len(accepted) >= target_precision:
            candidates.append((len(accepted), -threshold, correct / len(accepted)))
    if not candidates:
        return {"all_manual_review": True, "minimum_score": None, "validation_coverage": 0.0,
                "accepted_count": 0, "observed_accepted_precision": None,
                "target_precision": target_precision, "min_accepted": min_accepted, "score_floor": score_floor}
    count, negative_threshold, precision = max(candidates)
    return {"all_manual_review": False, "minimum_score": -negative_threshold,
            "validation_coverage": count / len(labels), "accepted_count": count,
            "observed_accepted_precision": precision,
            "target_precision": target_precision, "min_accepted": min_accepted, "score_floor": score_floor}


def train(train_path, validation_path, model_dir, version, *, failure_demo=False):
    if not version or not version.strip():
        raise ValueError("Model version must be nonempty")
    training = load_partition(train_path)
    validation = load_partition(validation_path)
    assert_disjoint(training, validation)
    classifier = DummyClassifier(strategy="most_frequent") if failure_demo else LogisticRegression(max_iter=1000, random_state=42)
    model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("classifier", classifier)])
    model.fit([r["text"] for r in training], [r["label"] for r in training])
    labels = [r["label"] for r in validation]
    predictions = model.predict([r["text"] for r in validation])
    scores = model.predict_proba([r["text"] for r in validation]).max(axis=1)
    policy = select_routing_policy(labels, predictions, scores)
    policy["staff_confirmation_required"] = True
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / "complaint_classifier.joblib"  # Retained workshop serving filename.
    joblib.dump(model, artifact)
    metadata = {
        "modelVersion": version, "labels": list(LABELS), "feature_columns": ["text"],
        "failure_demo": failure_demo, "sklearn_version": sklearn.__version__,
        "training_count": len(training), "validation_count": len(validation),
        "training_data_sha256": file_sha256(train_path),
        "validation_data_sha256": file_sha256(validation_path),
        "artifact_sha256": file_sha256(artifact),
        "development_text_hashes": sorted({text_hash(r["text"]) for r in training + validation}),
        "development_ticket_ids": sorted({r["ticket_id"] for r in training + validation}),
        "validation_report": classification_report(labels, predictions, labels=list(LABELS), output_dict=True, zero_division=0),
        "routing_policy": policy,
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (model_dir / "routing-policy.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    (model_dir / "model-version.txt").write_text(version + "\n", encoding="utf-8")
    if os.getenv("WORKSHOP_PACKAGE_MODEL") == "1":
        # A SageMaker training job tars /opt/ml/model itself; a processing job does not.
        with tarfile.open(model_dir / "model.tar.gz", "w:gz") as archive:
            for name in ("complaint_classifier.joblib", "model-version.txt", "metadata.json", "routing-policy.json"):
                archive.add(model_dir / name, arcname=name)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=["train"])
    parser.add_argument("--train", type=Path, default=Path(os.getenv("WORKSHOP_TRAIN_PATH", ROOT / "data/tickets/train.csv")))
    parser.add_argument("--validation", type=Path, default=Path(os.getenv("WORKSHOP_VALIDATION_PATH", ROOT / "data/tickets/validation.csv")))
    parser.add_argument("--model-dir", type=Path, default=Path(os.getenv("WORKSHOP_MODEL_DIR", ROOT / "artifacts")))
    parser.add_argument("--version", default=os.getenv("WORKSHOP_MODEL_VERSION", "tickets-local-v2"))
    parser.add_argument("--failure-demo", action="store_true", help="Deliberately train a most-frequent dummy model for local gate testing")
    args = parser.parse_args()
    result = train(args.train, args.validation, args.model_dir, args.version, failure_demo=args.failure_demo)
    print(json.dumps({key: result[key] for key in ("modelVersion", "training_count", "validation_count", "failure_demo", "routing_policy")}, indent=2))


if __name__ == "__main__":
    main()
