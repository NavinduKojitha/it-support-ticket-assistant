"""Ticket summaries from a managed foundation model (Amazon Bedrock Converse API).

Safety layers, in the order they run:
1. The caller has already masked PII and refused tickets with secrets (redaction.py).
2. Bedrock Guardrails screen the input (PII, harmful content, prompt attacks).
3. The model output is screened by the same guardrail on the way out.
4. This module validates the output: strict JSON schema, allowed values,
   word limits, no PII or secrets, no links, no requests for credentials.
Anything that fails is never shown to staff; the caller gets a status instead.

Adapted from the analyze function of
https://github.com/rav94/ai-signal-insight-action-workshop (MIT licence):
Converse request building, guardrail metadata and JSON extraction.
"""

import json
import os
import re
from pathlib import Path

from redaction import contains_sensitive_data

DEFAULT_MODEL_ID = "amazon.nova-lite-v1:0"
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "ticket-summary.txt"

URGENCY_VALUES = {"low", "medium", "high"}
CATEGORY_VALUES = {"account", "hardware", "network", "software", "unclear"}
REQUIRED_FIELDS = {"summary", "handoverNote", "urgency", "suggestedCategory", "nextSteps"}
LIMITS = {"summary": 40, "handoverNote": 60, "nextStep": 15}

UNSAFE_OUTPUT_PATTERNS = [
    re.compile(r"(?i)https?://|www\."),
    re.compile(r"(?i)\b(send|share|provide|tell|give|reply with)\b[^.]{0,40}\b(password|passcode|pin|otp|mfa code|token|secret)\b"),
]


class SummaryBlocked(Exception):
    """The guardrail intervened; no model text may be shown."""


class SummaryInvalid(ValueError):
    """The model answered, but the answer failed validation."""


def load_system_prompt():
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def build_request(model_id, system_prompt, ticket_text, guardrail=None, retry=False):
    user_text = f"<ticket>\n{ticket_text}\n</ticket>"
    if retry:
        user_text += (
            "\n\nYour previous answer could not be used. Return exactly one JSON "
            "object with the five required fields and nothing else."
        )
    request = {
        "modelId": model_id,
        "system": [{"text": system_prompt}],
        "messages": [{"role": "user", "content": [{"text": user_text}]}],
        "inferenceConfig": {"maxTokens": 400, "temperature": 0.0},
    }
    if guardrail:
        request["guardrailConfig"] = {
            "guardrailIdentifier": guardrail["id"],
            "guardrailVersion": guardrail["version"],
            "trace": "enabled",
        }
    return request


def extract_text(response):
    try:
        content = response["output"]["message"]["content"]
    except (KeyError, TypeError) as error:
        raise SummaryInvalid("response has no output.message.content") from error
    parts = [block["text"] for block in content if isinstance(block, dict) and isinstance(block.get("text"), str)]
    if not parts:
        raise SummaryInvalid("response has no text")
    return "".join(parts).strip()


def parse_json_object(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise SummaryInvalid("no JSON object in model output")
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError as error:
        raise SummaryInvalid("model output is not valid JSON") from error
    if not isinstance(value, dict):
        raise SummaryInvalid("model output must be a JSON object")
    return value


def _check_text(value, field, max_words):
    if not isinstance(value, str) or not value.strip():
        raise SummaryInvalid(f"{field} must be a non-empty string")
    value = " ".join(value.split())
    if len(value.split()) > max_words:
        raise SummaryInvalid(f"{field} must be at most {max_words} words")
    if contains_sensitive_data(value):
        raise SummaryInvalid(f"{field} contains personal data or a secret")
    if any(pattern.search(value) for pattern in UNSAFE_OUTPUT_PATTERNS):
        raise SummaryInvalid(f"{field} contains a link or asks for credentials")
    return value


def validate_summary(data):
    """Validate model output. Returns a clean dict or raises SummaryInvalid."""
    if set(data) != REQUIRED_FIELDS:
        raise SummaryInvalid(f"fields must be exactly {sorted(REQUIRED_FIELDS)}")
    urgency = data["urgency"].strip().lower() if isinstance(data["urgency"], str) else None
    if urgency not in URGENCY_VALUES:
        raise SummaryInvalid("urgency is not an allowed value")
    category = data["suggestedCategory"].strip().lower() if isinstance(data["suggestedCategory"], str) else None
    if category not in CATEGORY_VALUES:
        raise SummaryInvalid("suggestedCategory is not an allowed value")
    steps = data["nextSteps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 3:
        raise SummaryInvalid("nextSteps must be a list of 1 to 3 items")
    return {
        "summary": _check_text(data["summary"], "summary", LIMITS["summary"]),
        "handoverNote": _check_text(data["handoverNote"], "handoverNote", LIMITS["handoverNote"]),
        "urgency": urgency,
        "suggestedCategory": category,
        "nextSteps": [_check_text(step, "nextSteps item", LIMITS["nextStep"]) for step in steps],
    }


class BedrockSummarizer:
    """Calls Bedrock Converse with a guardrail and validates the answer."""

    def __init__(self, client, model_id=None, guardrail=None, system_prompt=None):
        self.client = client
        self.model_id = model_id or os.getenv("BEDROCK_MODEL_ID", DEFAULT_MODEL_ID)
        self.guardrail = guardrail
        self.system_prompt = system_prompt or load_system_prompt()

    def summarize(self, ticket_text):
        """Returns (validated summary, metadata). Raises SummaryBlocked,
        SummaryInvalid, or the client's own errors (dependency failure)."""
        last_error = None
        for attempt in (1, 2):
            request = build_request(self.model_id, self.system_prompt, ticket_text, self.guardrail, retry=attempt == 2)
            response = self.client.converse(**request)
            metadata = {
                "modelId": self.model_id,
                "attempts": attempt,
                "stopReason": response.get("stopReason"),
                "guardrail": "NOT_CONFIGURED" if not self.guardrail else "APPLIED",
                "latencyMs": response.get("metrics", {}).get("latencyMs"),
            }
            if response.get("stopReason") == "guardrail_intervened":
                metadata["guardrail"] = "INTERVENED"
                raise SummaryBlocked(metadata)
            try:
                return validate_summary(parse_json_object(extract_text(response))), metadata
            except SummaryInvalid as error:
                last_error = error
        raise last_error
