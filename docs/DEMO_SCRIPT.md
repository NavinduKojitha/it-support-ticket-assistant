# Demo video script (under 5 minutes)

Record the screen with your voice (for example the Windows Snipping Tool video
mode, or OBS). Have these tabs ready before you start: the architecture
diagram, SageMaker Studio Pipelines, Model Registry, GitHub Actions, and
CloudShell with the commands below already typed in history.

| Time | Show | Say (example) |
|---|---|---|
| 0:00–0:30 | `docs/architecture/it-ticket-assistant.png` | "This is an IT ticket assistant. A custom model recommends the support team, and Amazon Bedrock writes a handover note. Staff confirm everything." |
| 0:30–1:15 | Studio → Pipelines → execution graph, then the evaluation report | "The pipeline trains on fixed splits, evaluates on a held-out test set, and only registers the model if macro recall is at least 0.80." |
| 1:15–1:35 | CloudShell: `python3 scripts/failure-demo.py` | "Here a deliberately weak model gets 0.25 and is rejected. Registration is never called." |
| 1:35–2:00 | Model Registry → version → Approved; then GitHub Actions run | "A person approves the version. Deployment is a separate GitHub Actions workflow using OIDC, with no stored keys." |
| 2:00–2:40 | CloudShell: `invoke-endpoint` with `events/complaint.json` | "Authenticated inference with IAM. The endpoint returns the category, the score and the approved model version." |
| 2:40–3:20 | `python3 src/ticket_assistant.py events/complaint.json` | "Now the full assistant: the model routes the ticket and Bedrock writes a validated handover note." |
| 3:20–4:10 | `complaint-sensitive.json`, `ticket-secret.json`, `ticket-prompt-injection.json` | "Personal data is masked before Bedrock. A ticket with a password is never sent to the model. The guardrail blocks a prompt attack." |
| 4:10–4:45 | `--simulate-fm-outage` | "If Bedrock is unavailable, the ticket still gets routed and staff see a fallback message instead of an error." |
| 4:45–5:00 | Technical note | "Rollback uses blue/green with a latency alarm, or redeploying the last approved version. Details are in the technical note." |

Rubric items not shown in the video (rollback drill, CI runs, full logs) are
linked from the README's evidence section.
