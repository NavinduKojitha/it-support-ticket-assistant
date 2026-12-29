# Sample tickets

All names, emails, phone numbers and passwords in these files are fabricated
for testing. None belong to a real person or system.

| File | Scenario |
|---|---|
| complaint.json | Normal network ticket (VPN) |
| complaint-ambiguous.json, ticket-vague.json | Vague tickets: low confidence, manual triage |
| complaint-invalid.json | Invalid input (not a string) |
| complaint-sensitive.json | PII (name, email, phone): masked before the model |
| ticket-secret.json | A password in the ticket: never sent to the model |
| ticket-prompt-injection.json | Prompt attack: guardrail / prompt rules |
| ticket-abusive.json | Harmful content: guardrail |
| insight-example.json | Example endpoint output for src/action.py |
