# IT Support Ticket Assistant

Continuous assessment, Applied AI Deployment (MSc in Data Science and AI, University of Moratuwa).

A custom ML model recommends which IT team (account, hardware, network, software) should handle a support ticket. A managed foundation model (Amazon Bedrock) writes a short handover note. Helpdesk staff confirm every recommendation. Proposal: [PROPOSAL.md](PROPOSAL.md). Decisions: [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md).

![Architecture](docs/architecture/it-ticket-assistant.png)

## Where each assessment criterion is

| Criterion | Implementation | Evidence |
|---|---|---|
| Automated cloud ML pipeline | `scripts/pipeline-definition.py`, `scripts/deploy.sh`, `pipeline.yaml` | `evidence/aws/01-pipeline-execution.jpg` |
| Evaluation gate + failure test | `src/evaluate.py`, `src/quality_gate.py`, Condition step `CheckMacroRecall` (macro recall ≥ 0.80) | `evidence/local-failure-demo.json` (weak model rejected) |
| Registry, versioning, approval | `registry.yaml`, `PendingManualApproval` in the pipeline | `evidence/aws/02-…`, `04-registry-approved.jpg` |
| Separate CI/CD deployment | `.github/workflows/deploy-approved.yml` (OIDC, approved packages only) | `evidence/aws/03-…` (pending refused), `05a/05b` (approved deployed) |
| Authenticated inference | SageMaker Runtime with IAM/SigV4 (`src/ticket_assistant.py`) | `evidence/aws/06-authenticated-inference.*` |
| Rollback strategy | Blue/green + latency alarm (`template.yaml`, `scripts/deploy-approved.sh`); manual steps in the technical note | technical note |
| Foundation model integration | `src/fm_summary.py` (Bedrock Converse), `src/ticket_assistant.py` | `evidence/aws/08-assistant-scenarios.*` |
| Output validation | `validate_summary` in `src/fm_summary.py` | `tests/test_assistant.py` |
| Sensitive data protection | `src/redaction.py` (before the model) + `guardrail.yaml` | `tests/test_assistant.py` |
| Output safety / guardrails | `guardrail.yaml` (input and output) + output checks | `evidence/aws/07-guardrail-policy.jpg`, `08-…` |
| Dependency failure handling | `handle_ticket` in `src/ticket_assistant.py` | `evidence/aws/08-…` (Bedrock outage), `tests/test_assistant.py` |

## Repository layout

```
src/            training, evaluation, gate, serving, routing (ML)
                redaction.py, fm_summary.py, ticket_assistant.py (foundation model layer)
src/prompts/    system prompt for the handover note
scripts/        deploy, approved-model deployment, guardrail deployment, local demos
tests/          37 tests: data contracts, gate, routing, PII, output validation, failures
data/tickets/   200 synthetic tickets: train 140 / validation 30 / test 30
events/         sample tickets for each scenario (all personal data is fabricated)
*.yaml          CloudFormation: assets, Studio, registry, pipeline, endpoint, guardrail, GitHub OIDC role
docs/           architecture, AWS runbook, demo script, workshop reference docs
evidence/       local evidence; evidence/aws/ for cloud screenshots and outputs
```

## Run locally (no AWS)

Python 3.13:

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-app.txt
python -m unittest discover -s tests              # 37 tests
python scripts/local-check.py                     # train on train, pick threshold on validation
python scripts/failure-demo.py                    # weak model is rejected by the gate
python scripts/fm-local-demo.py                   # safety scenarios, Bedrock SIMULATED
```

## Run on AWS

Follow [docs/AWS-RUNBOOK.md](docs/AWS-RUNBOOK.md). Everything runs in AWS CloudShell (ap-south-1, Mumbai). Training runs as a SageMaker processing job on ml.t3.medium because new accounts have no training-job quota (`WORKSHOP_TRAINING_STEP=processing`). Clean up afterwards with [docs/costing.md](docs/costing.md).

Configuration comes from environment variables (`AWS_REGION`, `WORKSHOP_ACCOUNT_ID`, `BEDROCK_GUARDRAIL_ID`, `BEDROCK_GUARDRAIL_VERSION`, optional `BEDROCK_MODEL_ID`) and GitHub repository variables. **No credentials, keys or secrets are stored in this repository**; GitHub Actions uses OIDC.

## Evidence

- Local: [evidence/](evidence/), tests in [tests/](tests/).
- Cloud: [evidence/aws/](evidence/aws/): screenshots and output from the real AWS run (ap-south-1, 30 Dec 2026). Held-out macro recall **0.929** (gate 0.80).
- Demo video: see the Moodle demo submission. Script: [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

## Reused code and own contributions

Built on two MIT-licensed workshop repositories by Ravindu Fernando. Exactly what was reused and what was changed or added is listed in [PROVENANCE.md](PROVENANCE.md). Details of the adapted ML pipeline: [docs/ml-pipeline-details.md](docs/ml-pipeline-details.md).
