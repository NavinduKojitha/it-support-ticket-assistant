"""Reproducible local-only rejected model demonstration on separate fixtures."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import train
from evaluate import evaluate
from quality_gate import register_if_eligible


def script_module(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    base = ROOT / "artifacts/failure-demo"
    fixtures = base / "fixtures"
    script_module("local-check").write_fixture_partitions(fixtures)
    train(fixtures / "train/train.csv", fixtures / "validation/validation.csv", base / "model", "fixture-failure-demo", failure_demo=True)
    archive = script_module("package-model").package_model(base / "model")
    report = evaluate(archive, fixtures / "test/test.csv")
    register = Mock()
    decision = register_if_eligible(report, register)
    register.assert_not_called()
    assert not decision["gate_passed"]
    result = {
        "execution": "local_fixture_only", "model_type": "DummyClassifier-most_frequent",
        "real_held_out_test_evaluated": False, "fixture_evaluation_count": report["test_count"],
        "decision": decision, "registration_callback_count": register.call_count,
        "cloud_registration_attempted": False,
    }
    evidence = ROOT / "evidence"
    evidence.mkdir(exist_ok=True)
    (evidence / "local-failure-demo.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
