"""IT support ticket assistant: custom ML routing + foundation-model handover note.

Flow for one ticket:
  1. Validate the input.
  2. Screen locally (redaction.py): mask PII, stop on secrets.
  3. Classify with the approved SageMaker endpoint (IAM/SigV4-authenticated).
  4. Summarise with Amazon Bedrock (Converse + Guardrails), then validate.
  5. Combine. Every result needs staff confirmation; anything uncertain or
     failed goes to manual triage. A failed dependency never crashes the flow.

Run against AWS:
  python src/ticket_assistant.py events/complaint.json \
      --endpoint it-support-ticket-assistant --guardrail-id <id> --guardrail-version 1
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from action import CATEGORIES, decide
from fm_summary import BedrockSummarizer, SummaryBlocked, SummaryInvalid
from redaction import screen

MAX_TICKET_CHARS = 4_000
FALLBACK_SUMMARY = "Automatic summary unavailable. The ticket is kept for manual handling."
BLOCKED_SUMMARY = "Automatic summary withheld by the content safety policy. Please read the original ticket."
SECRET_SUMMARY = (
    "The ticket appears to contain a password, key or card number, so it was not sent "
    "to the AI model. Ask the employee to change that credential."
)


def log(event, **fields):
    # Never log ticket text: only IDs, statuses and error types.
    print(json.dumps({"event": event, **fields}, default=str), file=sys.stderr)


class SageMakerClassifier:
    """Calls the deployed endpoint. Authentication is AWS IAM (SigV4) via boto3."""

    def __init__(self, client, endpoint_name):
        self.client = client
        self.endpoint_name = endpoint_name

    def classify(self, text):
        response = self.client.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"message": text}).encode("utf-8"),
        )
        insight = json.loads(response["Body"].read())
        if insight.get("category") not in CATEGORIES:
            raise ValueError("endpoint returned an unknown category")
        score = insight.get("score")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("endpoint returned an invalid score")
        return insight


def ticket_id(text):
    return "T-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def handle_ticket(message, classifier, summarizer, minimum_score=None):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("ticket message must be a non-empty string")
    if len(message) > MAX_TICKET_CHARS:
        raise ValueError(f"ticket message must be at most {MAX_TICKET_CHARS} characters")

    tid = ticket_id(message)
    screened = screen(message.strip())
    result = {
        "ticketId": tid,
        "safety": {
            "piiMasked": screened["piiTypes"],
            "secretsFound": screened["secretTypes"],
            "sentToFoundationModel": False,
            "guardrail": None,
        },
        "dependencies": {"classifier": None, "foundationModel": None},
        "staffConfirmationRequired": True,
    }

    # Custom ML model. The endpoint sees only the screened text.
    insight = None
    try:
        insight = classifier.classify(screened["text"])
        result["classification"] = {k: insight[k] for k in ("category", "score", "modelVersion")}
        result["routing"] = decide(insight, minimum_score)
        result["dependencies"]["classifier"] = "ok"
    except Exception as error:  # dependency failure must not stop the ticket
        log("classifier_failed", ticketId=tid, errorType=type(error).__name__)
        result["classification"] = None
        result["routing"] = {"simulatedAction": "manual_triage", "queue": "review",
                             "reason": "classifier unavailable", "staffConfirmationRequired": True}
        result["dependencies"]["classifier"] = "failed"

    # Foundation model.
    if not screened["sendToFoundationModel"]:
        result["handover"] = {"status": "not_sent_secret_detected", "message": SECRET_SUMMARY}
        result["dependencies"]["foundationModel"] = "skipped"
    else:
        try:
            summary, meta = summarizer.summarize(screened["text"])
            result["safety"]["sentToFoundationModel"] = True
            result["safety"]["guardrail"] = meta["guardrail"]
            result["handover"] = {"status": "ok", **summary, "modelId": meta["modelId"]}
            result["dependencies"]["foundationModel"] = "ok"
            if insight and summary["suggestedCategory"] not in (insight["category"], "unclear"):
                # The two models disagree: do not auto-suggest a queue.
                result["routing"] = {**result["routing"], "simulatedAction": "manual_triage",
                                     "queue": "review", "reason": "ML and foundation model disagree"}
        except SummaryBlocked as blocked:
            result["safety"]["sentToFoundationModel"] = True
            result["safety"]["guardrail"] = "INTERVENED"
            result["handover"] = {"status": "blocked_by_guardrail", "message": BLOCKED_SUMMARY}
            result["dependencies"]["foundationModel"] = "blocked"
            log("guardrail_intervened", ticketId=tid, detail=blocked.args[0])
        except SummaryInvalid as invalid:
            result["safety"]["sentToFoundationModel"] = True
            result["handover"] = {"status": "invalid_output_discarded", "message": FALLBACK_SUMMARY}
            result["dependencies"]["foundationModel"] = "invalid_output"
            log("summary_invalid", ticketId=tid, reason=str(invalid))
        except Exception as error:  # timeout, throttling, access denied, outage
            result["handover"] = {"status": "unavailable", "message": FALLBACK_SUMMARY}
            result["dependencies"]["foundationModel"] = "failed"
            log("foundation_model_failed", ticketId=tid, errorType=type(error).__name__)

    if result["handover"]["status"] != "ok" and result["routing"].get("queue") != "review":
        result["routing"] = {**result["routing"], "note": "Summary missing: engineer must read the full ticket."}
    return result


def aws_clients(region):
    import boto3
    from botocore.config import Config

    config = Config(region_name=region, connect_timeout=3, read_timeout=20,
                    retries={"max_attempts": 2, "mode": "standard"})
    return boto3.client("sagemaker-runtime", config=config), boto3.client("bedrock-runtime", config=config)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ticket", type=Path, help='JSON file such as {"message": "..."}')
    parser.add_argument("--endpoint", default=os.getenv("WORKSHOP_STACK", "it-support-ticket-assistant"))
    parser.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1"))
    parser.add_argument("--model-id", default=os.getenv("BEDROCK_MODEL_ID"))
    parser.add_argument("--guardrail-id", default=os.getenv("BEDROCK_GUARDRAIL_ID"))
    parser.add_argument("--guardrail-version", default=os.getenv("BEDROCK_GUARDRAIL_VERSION"))
    parser.add_argument("--minimum-score", type=float, default=0.40)
    parser.add_argument("--simulate-fm-outage", action="store_true",
                        help="Point Bedrock at an unreachable endpoint to demonstrate safe failure")
    args = parser.parse_args()

    message = json.loads(args.ticket.read_text(encoding="utf-8")).get("message")
    if not args.guardrail_id or not args.guardrail_version:
        parser.error("set --guardrail-id and --guardrail-version (or BEDROCK_GUARDRAIL_ID/VERSION)")
    sagemaker, bedrock = aws_clients(args.region)
    if args.simulate_fm_outage:
        import boto3
        from botocore.config import Config
        bedrock = boto3.client("bedrock-runtime", region_name=args.region,
                               endpoint_url="https://bedrock-runtime.invalid.example",
                               config=Config(connect_timeout=2, read_timeout=2, retries={"max_attempts": 1}))
    result = handle_ticket(
        message,
        SageMakerClassifier(sagemaker, args.endpoint),
        BedrockSummarizer(bedrock, args.model_id, {"id": args.guardrail_id, "version": args.guardrail_version}),
        args.minimum_score,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
