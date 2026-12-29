#!/usr/bin/env bash
# Deploy the Bedrock guardrail and print the variables the assistant needs.
# Usage: bash scripts/deploy-guardrail.sh   (AWS_REGION defaults to us-east-1)
set -euo pipefail
cd "$(dirname "$0")/.."

export AWS_PAGER=""
region="${AWS_REGION:-us-east-1}"
stack="${WORKSHOP_STACK:-it-support-ticket-assistant}-guardrail"
revision="${GUARDRAIL_POLICY_REVISION:-1}"

aws cloudformation deploy \
  --region "$region" \
  --template-file guardrail.yaml \
  --stack-name "$stack" \
  --parameter-overrides "PolicyRevision=$revision" \
  --no-fail-on-empty-changeset

guardrail_id=$(aws cloudformation describe-stacks --region "$region" --stack-name "$stack" \
  --query "Stacks[0].Outputs[?OutputKey=='GuardrailId'].OutputValue" --output text)
guardrail_version=$(aws cloudformation describe-stacks --region "$region" --stack-name "$stack" \
  --query "Stacks[0].Outputs[?OutputKey=='GuardrailVersion'].OutputValue" --output text)

echo "export BEDROCK_GUARDRAIL_ID=$guardrail_id"
echo "export BEDROCK_GUARDRAIL_VERSION=$guardrail_version"
