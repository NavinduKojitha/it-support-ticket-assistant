# IT Support Ticket Assistant

Stage 1: the workshop's custom ML pipeline adapted to fixed IT ticket partitions.
This package is locally verified source code. It has not been deployed to AWS
and is not yet a complete assessment submission. Bedrock summaries and the
foundation-model safety workflow remain to be integrated.

The project starts from [Ravindu Fernando's SageMaker workshop](https://github.com/rav94/sagemaker-ai-signal-to-action-workshop),
commit `5454c52523bef9d89b21fedf38b1a65a1022b791`. Its MIT [LICENSE](LICENSE) is preserved.
See [PROVENANCE.md](PROVENANCE.md) for reused code and this project's changes.

## Local run on Windows

Run from this directory. Install Python 3.13 first, then use PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/local-check.py
.\.venv\Scripts\python.exe scripts/failure-demo.py
```

Linux/macOS: create a Python 3.13 virtual environment, install the same
requirements and use `python` for those commands. Local verification in this
chat used Python 3.12 with the pinned requirements; cloud containers use the
upstream Python 3.13 image and have not been built here.

`local-check.py` fits 140 training examples, selects a routing threshold using
30 validation examples, packages the model and runs one fictional inference.
It does not open the actual `data/tickets/test.csv`. The tokenizer/vectorizer
and classifier fit only the training text. IDs and labels never enter X.

`failure-demo.py` trains a deliberately poor most-frequent classifier on a
separate tiny fixture dataset. Its macro recall is 0.25, below the unchanged
0.80 gate. It verifies that the mock registration callback is never called
and writes `evidence/local-failure-demo.json`. This is local failure evidence,
not a SageMaker execution or a cloud registration rejection.

Local artifacts are in `artifacts/` and should not be committed. The model
archive retains the workshop filename `complaint_classifier.joblib` for serving
compatibility, plus `model-version.txt`, `metadata.json` and `routing-policy.json`.
Load only model archives produced by your trusted build: joblib is executable
serialization. Do not deploy the locally produced archive as cloud evidence.

## Try local HTTP inference

After running `local-check.py`, start the server:

```powershell
.\.venv\Scripts\python.exe src/serve.py serve --bind 127.0.0.1 --model-dir artifacts
```

In another PowerShell terminal:

```powershell
$ticket = @{message='My VPN connects but internal websites are unreachable.'} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8080/invocations -Method Post -ContentType application/json -Body $ticket
```

The response contains category, score, modelVersion and a routing recommendation.
Every recommendation requires staff confirmation. Below the validation-selected
threshold, the recommendation goes to the review queue. Local HTTP is a loopback
contract demonstration; AWS authenticated inference uses IAM/SigV4 through the
SageMaker Runtime API and still requires deployed evidence.

## Fixed data and release policy

| Category | Train | Validation | Test |
|---|---:|---:|---:|
| account | 35 | 7 | 8 |
| hardware | 35 | 7 | 8 |
| network | 35 | 8 | 7 |
| software | 35 | 8 | 7 |
| Total | 140 | 30 | 30 |

Data source: AI-authored fictional support requests, with no company tickets or
real employee data. See `data/tickets/README.txt` for the label policy and limits.
The earlier exploratory test result must not drive model settings or thresholds.

The registration gate requires held-out **macro recall >= 0.80**, including all
four classes. A failed evaluation blocks registration. A passing model is
registered as `PendingManualApproval`; deployment still requires human approval.
The threshold is a proposed release criterion, not a claimed score.

The routing threshold is a separate decision, with a fixed minimum score floor
of **0.40**. It maximises validation coverage at or above that floor
while requiring observed accuracy among accepted recommendations of at least
0.90 and at least five accepted examples. With no eligible threshold, all
requests go to manual triage. This small-sample rule is not probability
calibration or a guarantee of 90% future accuracy. The floor is a conservative
demonstration policy, not an out-of-scope detector. An irrelevant request can
still receive a high score, so all routing remains reviewed. The serving/action
path enforces the floor even when given an older policy or a lower CLI override.

`events/complaint-ambiguous.json` ("It is not working.") and
`events/ticket-vague.json` ("Help please") demonstrate manual triage. The
development check records and verifies both outcomes. The sensitive event is
an IT account-lockout ticket containing a fabricated name and example.com email
for the future PII/Bedrock demonstration. Safety controls are not yet implemented.

## Cloud pipeline, prepared but not executed

```mermaid
flowchart LR
  Train[train.csv] --> Build[Train model]
  Val[validation.csv] --> Build
  Build --> Evaluate[Evaluate model]
  Test[test.csv] --> Evaluate
  Evaluate --> Gate{Macro recall >= 0.80?}
  Gate -->|No| Fail[Fail without registration]
  Gate -->|Yes| Registry[Registry: pending approval]
  Registry --> Human[Human approval]
  Human --> Actions[Separate GitHub Actions deployment]
  Actions --> Endpoint[Authenticated SageMaker inference]
  Endpoint --> Review[Staff review of recommended routing]
```

`scripts/deploy.sh` hashes and uploads the three fixed partitions to an S3
prefix. The generated SageMaker training job receives only train and validation
channels. The evaluation job receives the model archive and test.csv, rejects
development/test ID or exact normalized-text overlap, then writes per-class
metrics, confusion matrix, predictions and macro recall to evaluation.json.
The native SageMaker Condition step controls registration. Deployment uses the
upstream approval checks, separate workflow, OIDC and versioned model packages.

Cloud prerequisites: an intended AWS account/profile/region, AWS CLI, Docker
with buildx, Bash (WSL, Git Bash or a Linux shell) and the necessary SageMaker
quotas. Use the upstream preflight and IAM instructions, with this project's
stack name and changed metric/data paths. Review the prepared source before
running cloud commands, which create billable resources.

Example in Bash, after setting your actual values:

```bash
export AWS_PROFILE="<your-profile>"
export AWS_REGION="<your-region>"
export WORKSHOP_ACCOUNT_ID="<your-account-id>"
export WORKSHOP_STACK="it-support-ticket-assistant"
bash scripts/deploy.sh tickets-pipeline-v1
```

Inspect the resulting pipeline, evaluation report and exact model package in
AWS. Approve a passing package, configure GitHub OIDC using
`scripts/setup-github-iam.sh` and the repository variables in
`docs/model-registry-ci-cd.md`, then run the separate deployment workflow with
the approved package ARN. Use `events/complaint.json` for authenticated inference
and verify the returned modelVersion matches the approved release. Capture real
AWS execution ARNs and screenshots before following `docs/costing.md` to clean up.
No AWS account values or credentials are stored in this package.

If you intentionally run evaluation locally, use:

```powershell
.\.venv\Scripts\python.exe src/evaluate.py --model artifacts/model.tar.gz --data data/tickets/test.csv --report artifacts/evaluation.json
.\.venv\Scripts\python.exe src/quality_gate.py artifacts/evaluation.json
```

This consumes the held-out test for that frozen candidate and is still not cloud
evidence. The gate CLI exits 0 on pass, 3 on rejection, and never registers a
model. Do not tune from the test errors and keep reusing that set as unbiased
final evidence. Further tuning from those errors needs an independent holdout.

## Verification and remaining work

- 15 local contract tests passed: split loading, leakage rejection, evaluation,
  gate boundaries/invalid values, rejected-model registration side effects,
  pipeline wiring, routing floor/legacy-policy handling, vague-input review,
  LF-only shell/Python sources, HTTP health/inference and malformed-input handling.
- Full 140/30 development run and fixture-only failure demo succeeded.
- Docker build/container CI, Bash syntax checks, CloudFormation deployment,
  SageMaker execution, GitHub Actions, authenticated cloud inference and rollback
  have not been executed here. Docker/AWS CLI were unavailable and the system's
  Bash launcher was blocked by the sandbox; Git Bash also failed before parsing
  with an MSYS named-object access-denied error. `evidence/shell-syntax-check.json`
  records that limitation. LF bytes are verified independently.
- Bedrock integration, pre-invocation sensitive-data protection, output checks,
  guardrails, dependency failure handling, final architecture, one-page technical
  decision note and the recorded demo remain assessment work.

CI uses separate fixture data for its container/evaluation contracts. It does
not score the real held-out test on every commit. Original workshop documents,
specs and tasks are retained as reference and may still use complaint categories,
75/25 splits or billing recall. This README and the adapted source define the
IT ticket implementation. The original README is `docs/upstream-README.md`.

`.gitattributes` enforces LF for `*.sh` and `*.py`; the existing files were also
converted to LF. CI checks LF bytes and runs `bash -n` on every shell script.
