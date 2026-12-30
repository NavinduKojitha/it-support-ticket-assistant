# AWS runbook (AWS CloudShell, no local tools needed)

Region: **ap-south-1 (Mumbai)**, the only Region a new Free plan account can use. Everything runs in AWS CloudShell in the AWS Console,
so no AWS CLI or Docker is needed on your own computer. Expected cost on a new
account: a few US dollars, covered by Free Tier credits. **Run the clean-up
at the end.**

Take a screenshot at every step marked 📸. These are the evidence for marking.

## 0. Open CloudShell and get the code

```bash
git clone https://github.com/<your-user>/it-support-ticket-assistant.git
cd it-support-ticket-assistant
export AWS_REGION=ap-south-1
export WORKSHOP_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export WORKSHOP_STACK=it-support-ticket-assistant
# New accounts have a training-job quota of 0 for every instance type, but a
# processing-job quota of 4 for ml.t3.medium, so train with a processing job.
export WORKSHOP_TRAINING_STEP=processing
export WORKSHOP_TRAINING_INSTANCE_TYPE=ml.t3.medium
export WORKSHOP_EVALUATION_INSTANCE_TYPE=ml.t3.medium
export WORKSHOP_INSTANCE_TYPE=ml.t2.medium
# On-demand Llama 3 is legacy in ap-south-1; Nova Lite via the APAC profile works.
export BEDROCK_MODEL_ID=apac.amazon.nova-lite-v1:0
docker buildx version || {   # add buildx if CloudShell does not have it
  mkdir -p ~/.docker/cli-plugins
  curl -sSL -o ~/.docker/cli-plugins/docker-buildx \
    https://github.com/docker/buildx/releases/download/v0.19.3/buildx-v0.19.3.linux-amd64
  chmod +x ~/.docker/cli-plugins/docker-buildx
}
```

## 1. Train, evaluate, gate and register (SageMaker Pipeline)

```bash
bash scripts/deploy.sh tickets-v1
```

The script builds and pushes the training/serving images, uploads the three
data splits, creates the stacks and starts the pipeline.

📸 SageMaker AI → Studio → Pipelines → the execution graph (Train → Evaluate →
CheckMacroRecall → RegisterCandidate), and the evaluation report (macro recall).

## 2. Show the gate rejecting a weak model (local test, required by the brief)

```bash
python3 -m pip install -q -r requirements.txt
python3 scripts/failure-demo.py
```

📸 The output: macro recall 0.25 < 0.80, `registration_performed: false`.

## 3. Approve the model version

SageMaker AI → Models → Registered models → `it-support-ticket-assistant-...`
→ version 1 → **Update status → Approved**, with a comment.

📸 The version page showing *Approved*.

## 4. Deploy with the separate GitHub Actions workflow

One-time OIDC setup (replace `<user>`):

```bash
bash scripts/setup-github-iam.sh "repo:<user>/it-support-ticket-assistant:ref:refs/heads/main"
```

Then in GitHub → Settings → Secrets and variables → Actions → **Variables**,
add the variables the script prints (see `docs/model-registry-ci-cd.md`).
GitHub → Actions → **Deploy approved model** → Run workflow → paste the
approved model package ARN.

📸 The successful workflow run, and SageMaker AI → Endpoints → *InService*.

## 5. Authenticated inference against the deployed model

```bash
aws sagemaker-runtime invoke-endpoint --endpoint-name "$WORKSHOP_STACK" \
  --content-type application/json --body fileb://events/complaint.json out.json && cat out.json
```

📸 The response: category, score and `modelVersion` = `tickets-v1`.

## 6. Foundation model (Bedrock) with guardrail

```bash
bash scripts/deploy-guardrail.sh          # prints two export lines: run them
python3 -m pip install -q -r requirements-app.txt
python3 src/ticket_assistant.py events/complaint.json            # normal ticket
python3 src/ticket_assistant.py events/complaint-sensitive.json  # PII masked
python3 src/ticket_assistant.py events/ticket-secret.json        # not sent to the model
python3 src/ticket_assistant.py events/ticket-prompt-injection.json   # guardrail
python3 src/ticket_assistant.py events/ticket-abusive.json       # guardrail
python3 src/ticket_assistant.py events/complaint.json --simulate-fm-outage  # fallback
```

If Bedrock says the model is not available, list the inference profiles with
`aws bedrock list-inference-profiles` and set `BEDROCK_MODEL_ID` to one that answers.

📸 Each output, and Bedrock → Guardrails → the guardrail's policies.

## 7. Clean up (important)

Follow `docs/costing.md`. At minimum delete the endpoint stack first:

```bash
aws cloudformation delete-stack --stack-name "$WORKSHOP_STACK"
aws cloudformation delete-stack --stack-name "$WORKSHOP_STACK-guardrail"
```
