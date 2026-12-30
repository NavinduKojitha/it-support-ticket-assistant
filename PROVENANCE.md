# Source and changes

Base: https://github.com/rav94/sagemaker-ai-signal-to-action-workshop

Frozen source commit: `5454c52523bef9d89b21fedf38b1a65a1022b791`.
The workshop MIT licence and copyright notice are preserved in LICENSE.

Reused: training/serving container structure, TF-IDF + logistic-regression
baseline, HTTP inference contract, SageMaker pipeline structure, CloudFormation
templates, IAM/OIDC setup, approved-package deployment workflow and rollback
implementation. Retained docs/specs/tasks/data/complaints.csv are workshop
reference material, not newly authored assessment work.

Changes to the first repository:

- New fictional IT ticket partitions (140 training, 30 validation, 30 test).
- Replaced dataset.py with fixed-partition loading and overlap checks.
- Refactored train.py into an importable training function and CLI, with
  validation-only routing policy selection and reproducibility metadata.
- Refactored evaluate.py to consume only a supplied independent partition,
  check artifact/partition integrity and report all four classes and macro recall.
- Added quality_gate.py with a 0.80 macro-recall gate and rejected-registration
  demonstration. Adapted the native SageMaker Condition to the same metric.
- Updated deployment uploads/channels, Docker inputs, archive members, routing
  categories, human confirmation, inference examples and default stack names.
- Added cross-platform packaging/local checks, fixture-only failure demonstration
  and 15 contract tests. Container smoke checks use fixture partitions.
- Pinned transitive dependency versions resolved in the local environment.
- Added this README, provenance, code-change inventory and local evidence.
- Review revision: normalised shell/Python files to LF and added .gitattributes;
  enforced a 0.40 routing floor, added vague-request regression checks and
  replaced legacy sample events with IT tickets and explicitly fabricated PII.

Second repository: https://github.com/rav94/ai-signal-insight-action-workshop

Frozen source commit: `74b0a0ea2fac41946e98e33c103652656b427cb9` (MIT licence).

Reused from it (adapted): the Bedrock guardrail CloudFormation resource and
version pattern (now `guardrail.yaml`), and the Converse request building and
JSON extraction approach (now in `src/fm_summary.py`). Its event-driven
Lambda/API Gateway/DynamoDB application was not reused.

Added for the foundation model part of this assessment:

- `src/redaction.py`: local PII masking and secret detection before any model call.
- `src/fm_summary.py`: IT handover-note prompt, guardrail attachment, strict
  output validation (schema, allowed values, word limits, PII, links,
  credential requests), one retry.
- `src/ticket_assistant.py`: combines the SageMaker classifier and the
  Bedrock summary; safe fallback for every dependency failure; manual triage
  when the two models disagree.
- `guardrail.yaml`: IT-specific policy (passwords, AWS keys and card numbers
  blocked; personal data anonymised; prompt-attack filter).
- `scripts/deploy-guardrail.sh`, `scripts/fm-local-demo.py`, new sample events,
  22 new tests in `tests/test_assistant.py`.
- `PROPOSAL.md`, `TECHNICAL_NOTE.md`, architecture diagram, AWS runbook, demo script.
- `scripts/deploy.sh` and `scripts/setup-github-iam.sh`: AWS_PROFILE made
  optional so they run in AWS CloudShell.

## Use of AI tools

I (Balasooriya N.K., 268314M) used AI assistants (ChatGPT/Codex and Claude) to
help draft the synthetic dataset, code changes and documentation listed above.
I reviewed the outputs, ran the tests, and ran the pipeline and deployment in my
own AWS account. I approved the model release myself and recorded the demo.
