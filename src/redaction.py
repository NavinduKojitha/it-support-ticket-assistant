"""Local sensitive-data screening that runs BEFORE any text leaves the application.

This is the first protection layer. Amazon Bedrock Guardrails (guardrail.yaml)
is the second layer and also screens the model's output.

Two kinds of findings:
- PII (email, phone, IP address, employee ID): masked with a typed placeholder,
  so the ticket can still be summarised without exposing the person.
- Secrets (passwords, API keys, card numbers): the ticket is NOT sent to the
  foundation model at all. A secret in a support ticket must be rotated, and a
  summary is not worth the extra exposure.
"""

import re

# Order matters: secrets first, so a password that looks like a phone number
# is still treated as a secret.
SECRET_PATTERNS = {
    "PASSWORD": re.compile(
        # Needs "is", "=" or ":" and a value with a digit or symbol, so that
        # "password reset" or "password is expired" are not treated as secrets.
        r"(?i)\b(?:password|passwd|pwd|passcode|pin)\b\s*(?:is|was|=|:)\s*[\"']?(?P<value>(?=\S*[\d\W])\S{4,})"
    ),
    "AWS_ACCESS_KEY": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "API_KEY": re.compile(r"(?i)\b(?:api[_ -]?key|token|secret)\b\s*(?:is|=|:)\s*(?P<value>[A-Za-z0-9_\-]{12,})"),
    "CARD_NUMBER": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
}

PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "PHONE": re.compile(r"(?<!\w)(?:\+?\d{1,3}[ -]?)?(?:\(?\d{2,4}\)?[ -]?)\d{3}[ -]?\d{3,4}(?!\w)"),
    "IP_ADDRESS": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "EMPLOYEE_ID": re.compile(r"(?i)\b(?:EMP|EID|STAFF)[- ]?\d{3,8}\b"),
}


def _luhn_valid(digits):
    total, parity = 0, len(digits) % 2
    for index, char in enumerate(digits):
        number = int(char)
        if index % 2 == parity:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return total % 10 == 0


def find_secrets(text):
    """Return the secret types present in text (never the secret values)."""
    found = []
    for kind, pattern in SECRET_PATTERNS.items():
        for match in pattern.finditer(text):
            if kind == "CARD_NUMBER":
                digits = re.sub(r"\D", "", match.group(0))
                if not (13 <= len(digits) <= 19 and _luhn_valid(digits)):
                    continue
            found.append(kind)
            break
    return found


def redact_pii(text):
    """Mask PII with typed placeholders. Returns (redacted_text, sorted types)."""
    types = set()
    redacted = text
    for kind, pattern in PII_PATTERNS.items():
        redacted, count = pattern.subn(f"[{kind}]", redacted)
        if count:
            types.add(kind)
    return redacted, sorted(types)


def screen(text):
    """Screen a ticket before it is sent to any external model.

    Returns a dict with:
      text          the text that may be sent onward (PII masked)
      piiTypes      PII types that were masked
      secretTypes   secret types found (if any, do not call the foundation model)
      sendToFoundationModel  False when a secret was found
    """
    if not isinstance(text, str):
        raise ValueError("ticket text must be a string")
    secrets = find_secrets(text)
    redacted, pii_types = redact_pii(text)
    if secrets:
        # Also mask the secret values in what we keep, in case it is logged or
        # classified later.
        for kind in secrets:
            pattern = SECRET_PATTERNS[kind]
            if "value" in pattern.groupindex:
                redacted = pattern.sub(lambda m: m.group(0).replace(m.group("value"), f"[{kind}]"), redacted)
            else:
                redacted = pattern.sub(f"[{kind}]", redacted)
    return {
        "text": redacted,
        "piiTypes": pii_types,
        "secretTypes": secrets,
        "sendToFoundationModel": not secrets,
    }


def contains_sensitive_data(text):
    """Used on MODEL OUTPUT: True if any PII or secret pattern appears."""
    if find_secrets(text):
        return True
    return any(pattern.search(text) for pattern in PII_PATTERNS.values())
