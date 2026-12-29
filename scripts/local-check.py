"""Train on development partitions only. Do not open the real held-out test file."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import train
from serve import classify
import joblib


def write_fixture_partitions(directory):
    """Tiny intentionally obvious fixture for contract tests, never real evidence."""
    vocabulary = {"account": "password authentication permission", "hardware": "broken screen battery",
                  "network": "wifi dns connection", "software": "application crash installer"}
    directory = Path(directory)
    for split in ("train", "validation", "test"):
        folder = directory / split
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ticket_id", "text", "label"])
            for label, words in vocabulary.items():
                for index in range(3):
                    writer.writerow([f"fixture-{split}-{label}-{index}", f"{words} needs assistance. Fictional {split} example {index}.", label])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-data-dir", type=Path, help="Write standalone test fixtures and exit")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    if args.fixture_data_dir:
        write_fixture_partitions(args.fixture_data_dir)
        return
    metadata = train(ROOT / "data/tickets/train.csv", ROOT / "data/tickets/validation.csv", args.model_dir, "tickets-local-v2")
    spec = importlib.util.spec_from_file_location("package_model", ROOT / "scripts/package-model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archive = module.package_model(args.model_dir)
    model = joblib.load(args.model_dir / "complaint_classifier.joblib")
    insight = classify(model, metadata["modelVersion"], {"message": "My VPN connects but internal websites are unreachable."}, metadata["routing_policy"])
    manual_examples = []
    for name in ("complaint-ambiguous.json", "ticket-vague.json"):
        payload = json.loads((ROOT / "events" / name).read_text(encoding="utf-8"))
        result = classify(model, metadata["modelVersion"], payload, metadata["routing_policy"])
        assert result["routing"]["simulatedAction"] == "manual_triage", result
        manual_examples.append({"event_file": name, "message": payload["message"], "inference": result})
    result = {
        "execution": "local_only", "held_out_test_evaluated": False,
        "training_count": metadata["training_count"], "validation_count": metadata["validation_count"],
        "validation_macro_recall": metadata["validation_report"]["macro avg"]["recall"],
        "routing_policy": metadata["routing_policy"], "example_inference": insight,
        "manual_triage_examples": manual_examples,
        "archive": str(archive), "cloud_resources_created": False,
    }
    (args.model_dir / "local-check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
