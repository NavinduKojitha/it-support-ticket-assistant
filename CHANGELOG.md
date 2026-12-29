# Review revision

## Shell portability

All five scripts/*.sh files and the Python source files were converted from
CRLF to LF where needed. .gitattributes enforces LF on shell/Python checkout.
The regression suite checks the actual source bytes, and CI retains its
`bash -n` check. Local Git Bash was blocked by the sandbox before parsing;
that attempt is recorded without claiming a syntax pass.

## Manual triage

Routing threshold selection now starts at a minimum score of 0.40. The action
path also enforces that floor for older policies and lower CLI overrides.
The validation-selected threshold is now 0.40, with 15/30 validation tickets
receiving a category recommendation and the other 15 going to manual triage.
Every recommendation still requires staff confirmation.

The real development model sends both "It is not working." (score about 0.312)
and "Help please" (about 0.378) to manual triage. These checks are separate from
the unchanged held-out test set. The floor remains a heuristic, not a general
out-of-scope detector or calibrated probability guarantee.

## IT sample events

The sensitive sample is now an IT account-lockout request with a clearly
fabricated name and example.com email. The ambiguous sample is a vague IT
support request, and ticket-vague.json provides the second manual-triage demo.
No PII screening or Bedrock invocation is claimed by these sample files alone.

## Verification

15 local contract tests pass. Development training/validation and the rejected
dummy-model fixture demo pass. No new held-out performance result was computed.
See evidence/review-fixes.json and evidence/local-contract-tests.txt.

# Foundation model stage

Added the Bedrock layer (redaction, Converse summary with guardrail, output
validation, safe fallbacks), the guardrail template, new sample tickets and
22 tests (37 in total). Added the proposal, technical note, architecture
diagram, AWS CloudShell runbook and demo script. Made AWS_PROFILE optional
for CloudShell.
