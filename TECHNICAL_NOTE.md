# Technical Decision Note: IT Support Ticket Assistant

**Use case.** A custom ML model recommends which team (account, hardware, network, software) should handle an IT ticket; a managed foundation model writes a short handover note. Helpdesk staff confirm every recommendation.

**Architecture decisions.** AWS, building on the workshop code (reuse and own changes are listed in `PROVENANCE.md`). The classifier is TF-IDF with logistic regression, enough for 200 synthetic tickets. Fixed, hashed partitions (140 train / 30 validation / 30 test) with overlap checks keep test tickets out of training. A SageMaker Pipeline (ap-south-1) trains, evaluates and registers; training runs as a processing job on ml.t3.medium because new accounts have no training-job quota; a **separate** GitHub Actions workflow deploys only approved packages, through an OIDC role (no stored keys). Inference is IAM-authenticated (SigV4). Bedrock is called through the Converse API (Amazon Nova Lite by default), so the model can be swapped without code changes.

**Registration and release criteria.**

1. *Gate:* held-out macro recall ≥ 0.80 over all four classes, so a model cannot pass while failing one team (cloud run: 0.929; network recall 0.71 is the weakest class). Below it, the pipeline's Fail step stops and nothing is registered (shown with a deliberately poor model, macro recall 0.25).
2. *Approval:* passing models are registered as `PendingManualApproval`; the deploy workflow refuses anything not `Approved`.
3. *Release check:* after deployment the endpoint must return the approved `modelVersion`.
4. *Routing:* threshold chosen on validation data only, floor 0.40; below it, manual triage.

**Foundation model safety.**

- *Before the model:* emails, phones, IPs and employee IDs are masked. A ticket with a password, key or card number is **not sent** to the model.
- *Bedrock Guardrail* on input and output: personal data anonymised, credentials blocked, harmful-content and prompt-attack filters.
- *Output validation:* exact JSON fields, allowed values, word limits; no PII, links or requests for credentials. One retry, then the output is discarded. If the two models disagree on the category, manual triage.

**Failure handling.** A failed dependency never stops a ticket. Classifier down → manual triage. Bedrock timeout, throttling or outage → "summary unavailable" fallback, routing still shown. Guardrail intervention → model text withheld. 37 automated tests cover these paths.

**Rollback.** *Automatic:* blue/green endpoint updates roll back when the candidate's CloudWatch latency alarm fires. *Manual:* mark the faulty version `Rejected`, then run the deploy workflow with the last good `Approved` ARN. *Verify:* the endpoint is `InService` on the expected configuration, a test ticket returns the previous `modelVersion`, and CloudWatch shows no invocation errors.

**Limitations.** A 30-ticket synthetic test set gives a coarse, likely optimistic score, and some tickets contain strong word cues. Regex cannot find every name, so the guardrail is the second layer.
