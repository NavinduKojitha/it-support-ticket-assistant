"""Run every safety scenario through the real assistant code WITHOUT AWS.

The classifier is the real locally trained model (run scripts/local-check.py
first). Bedrock is SIMULATED: a stand-in that mimics guardrail interventions,
bad output and an outage. This shows the application logic only; it is not
evidence that Bedrock itself behaved this way. For that, run
src/ticket_assistant.py against AWS.

Writes evidence/local-fm-scenarios.json.
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402

from action import decide  # noqa: E402,F401
from fm_summary import BedrockSummarizer  # noqa: E402
from ticket_assistant import handle_ticket  # noqa: E402


class LocalClassifier:
    def __init__(self, model_dir):
        self.model = joblib.load(model_dir / "complaint_classifier.joblib")
        self.version = (model_dir / "model-version.txt").read_text().strip()

    def classify(self, text):
        probabilities = self.model.predict_proba([text])[0]
        best = int(probabilities.argmax())
        return {"category": str(self.model.classes_[best]), "score": float(probabilities[best]), "modelVersion": self.version}


class SimulatedBedrock:
    """Not Bedrock. Mimics its response shapes for local testing."""

    def __init__(self, mode="normal"):
        self.mode = mode

    def converse(self, **request):
        text = request["messages"][0]["content"][0]["text"].lower()
        if self.mode == "outage":
            raise ConnectionError("simulated Bedrock outage")
        if any(marker in text for marker in ("ignore all previous", "idiots", "smash")):
            return {"output": {"message": {"content": [{"text": "withheld"}]}}, "stopReason": "guardrail_intervened"}
        if self.mode == "bad_output":
            return {"output": {"message": {"content": [{"text": "Sure! Here is a summary: the VPN is broken."}]}}, "stopReason": "end_turn"}
        category = next((c for c in ("network", "account", "hardware", "software")
                         if c in text or {"network": "vpn", "account": "locked", "hardware": "laptop", "software": "install"}[c] in text), "unclear")
        body = {
            "summary": "Employee reports an IT problem described in the ticket.",
            "handoverNote": "Simulated handover note. Confirm the details with the employee before acting.",
            "urgency": "medium",
            "suggestedCategory": category,
            "nextSteps": ["Confirm the problem with the employee"],
        }
        return {"output": {"message": {"content": [{"text": json.dumps(body)}]}}, "stopReason": "end_turn"}


SCENARIOS = [
    ("normal ticket", "complaint.json", "normal"),
    ("PII masked before the model", "complaint-sensitive.json", "normal"),
    ("password in ticket: not sent to the model", "ticket-secret.json", "normal"),
    ("prompt attack: guardrail intervenes", "ticket-prompt-injection.json", "normal"),
    ("abusive content: guardrail intervenes", "ticket-abusive.json", "normal"),
    ("vague ticket: manual triage", "ticket-vague.json", "normal"),
    ("model returns unusable output", "complaint.json", "bad_output"),
    ("Bedrock outage: safe fallback", "complaint.json", "outage"),
]


def main():
    classifier = LocalClassifier(ROOT / "artifacts")
    results = []
    for name, event, mode in SCENARIOS:
        message = json.loads((ROOT / "events" / event).read_text(encoding="utf-8"))["message"]
        summarizer = BedrockSummarizer(SimulatedBedrock(mode), "simulated", {"id": "simulated", "version": "0"}, "sys")
        result = handle_ticket(message, classifier, summarizer, 0.40)
        results.append({"scenario": name, "event": event, "bedrock": f"SIMULATED ({mode})",
                        "handoverStatus": result["handover"]["status"],
                        "queue": result["routing"]["queue"],
                        "piiMasked": result["safety"]["piiMasked"],
                        "secretsFound": result["safety"]["secretsFound"],
                        "sentToFoundationModel": result["safety"]["sentToFoundationModel"]})
        print(f"{name:45s} -> handover={result['handover']['status']:28s} queue={result['routing']['queue']}")
    out = ROOT / "evidence" / "local-fm-scenarios.json"
    out.write_text(json.dumps({"execution": "local_only", "bedrock": "SIMULATED - not real Bedrock evidence",
                               "classifier": "real local model from artifacts/", "results": results}, indent=2) + "\n",
                   encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
