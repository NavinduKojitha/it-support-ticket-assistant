"""Apply a classroom routing policy to a validated insight."""

import argparse
import json
from pathlib import Path


CATEGORIES = {"account", "hardware", "network", "software"}
MINIMUM_ROUTING_SCORE = 0.40


def decide(insight, minimum_score):
    if not isinstance(insight, dict):
        raise ValueError("insight must be a JSON object")
    category = insight.get("category")
    score = insight.get("score")
    model_version = insight.get("modelVersion")
    if not isinstance(category, str) or category not in CATEGORIES:
        raise ValueError("invalid category")
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise ValueError("invalid score")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("invalid model version")
    if minimum_score is not None and (type(minimum_score) not in (int, float) or not 0 <= minimum_score <= 1):
        raise ValueError("minimum score must be between 0 and 1")

    # Preserve the floor even if an old policy or a CLI override is too permissive.
    effective_minimum = None if minimum_score is None else max(MINIMUM_ROUTING_SCORE, minimum_score)
    should_review = effective_minimum is None or score < effective_minimum
    return {
        "simulatedAction": "manual_triage" if should_review else "suggest_route_for_staff_review",
        "queue": "review" if should_review else category,
        "modelVersion": model_version,
        "staffConfirmationRequired": True,
        "effectiveMinimumScore": effective_minimum,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("insight", type=Path)
    parser.add_argument("--minimum-score", type=float, help="Explicit override; otherwise use the validation-selected policy")
    parser.add_argument("--policy", type=Path, default=Path("artifacts/routing-policy.json"))
    args = parser.parse_args()
    try:
        minimum_score = args.minimum_score
        if minimum_score is None:
            policy = json.loads(args.policy.read_text(encoding="utf-8"))
            minimum_score = None if policy["all_manual_review"] else policy["minimum_score"]
        result = decide(json.loads(args.insight.read_text()), minimum_score)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Action rejected: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
