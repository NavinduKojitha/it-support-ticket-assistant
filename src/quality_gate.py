"""Local counterpart of the SageMaker registration condition; no AWS calls."""
import argparse
import json
import math
from pathlib import Path

from dataset import LABELS

MINIMUM_MACRO_RECALL = 0.80
METRIC_PATH = "multiclass_classification_metrics.macro_recall.value"


def gate_decision(report, minimum=MINIMUM_MACRO_RECALL):
    if type(minimum) not in (int, float) or not math.isfinite(minimum) or not 0 <= minimum <= 1:
        raise ValueError("Minimum recall must be a finite number between 0 and 1")
    value = report["multiclass_classification_metrics"]["macro_recall"]["value"]
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid macro recall")
    support = report["class_support"]
    if set(support) != set(LABELS) or any(type(n) is not int or n <= 0 for n in support.values()):
        raise ValueError("Evaluation must contain all four classes with positive support")
    if type(report["test_count"]) is not int or sum(support.values()) != report["test_count"]:
        raise ValueError("Class support does not match evaluation count")
    passed = value >= minimum
    return {"gate_passed": passed, "macro_recall": value, "minimum_macro_recall": minimum,
            "registration_eligible": passed, "registration_performed": False,
            "next_step": "pending_manual_approval_after_registration" if passed else "reject_without_registration"}


def register_if_eligible(report, register):
    """Used by local tests to demonstrate no registration side effect on failure."""
    decision = gate_decision(report)
    if decision["gate_passed"]:
        register()
        decision["registration_performed"] = True
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    decision = gate_decision(json.loads(args.report.read_text(encoding="utf-8")))
    print(json.dumps(decision, indent=2))
    raise SystemExit(0 if decision["gate_passed"] else 3)


if __name__ == "__main__":
    main()
