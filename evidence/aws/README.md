# Cloud evidence (AWS ap-south-1, 2026-12-30)

Captured from the real AWS run with AWS CloudShell and GitHub Actions.
Account: new AWS Free plan account (Mumbai Region only). Steps: docs/AWS-RUNBOOK.md.

| File | Shows |
|---|---|
| 01-pipeline-execution.jpg | SageMaker Pipeline execution `x4glvxu5yl7x`: TrainModel, EvaluateModel, CheckMacroRecall, RegisterCandidate all Succeeded |
| 02-evaluation-and-registry-pending.jpg, 02-evaluation-summary.json | Held-out test (30 tickets): macro recall 0.929, accuracy 0.933, per-class metrics, confusion matrix; model package v1 registered as PendingManualApproval |
| 03-deploy-blocked-pending-approval.jpg | Separate GitHub Actions deploy workflow (OIDC role) refuses the package while it is PendingManualApproval |
| 04-registry-approved.jpg | Model package v1 approved by the project owner, with the review note |
| 05a/05b-github-actions-deploy*.jpg | Deploy workflow run #2: approved package deployed by CloudFormation, endpoint InService, release check returns modelVersion tickets-v1 |
| 06-authenticated-inference.jpg/.txt | IAM SigV4 invocation succeeds; the same request without credentials gets HTTP 403 |
| 07-guardrail-policy.jpg | Bedrock guardrail v1: content filters, prompt-attack filter, PII anonymise, credentials block |
| 08-assistant-scenarios.jpg/.jsonl | `src/ticket_assistant.py` against the live endpoint and Bedrock (Amazon Nova Lite, APAC profile): normal, PII masked, password not sent, prompt attack and abuse blocked by the guardrail, vague ticket to manual triage, Bedrock outage fallback |

Notes:
- New accounts have a training-job instance quota of 0, so the pipeline trains with a SageMaker
  processing job on ml.t3.medium (`WORKSHOP_TRAINING_STEP=processing`). Every other step is unchanged.
- The failing-model gate test is local, as the brief allows: ../local-failure-demo.json.
