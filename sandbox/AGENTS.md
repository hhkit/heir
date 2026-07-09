# Sandbox Agent Instructions

These instructions apply to sandbox-only MVP work. Do not treat them as
upstream HEIR policy.

## MVP Planning Docs

When maintaining an MVP plan with a companion questions file:

- Keep settled decisions in the main MVP or design doc.
- Keep only unresolved questions in the questions doc.
- When the user answers questions, fold satisfactory answers into the main doc.
- Remove answered questions from the questions doc.
- If an answer requires research, do the research, cite or link sources in a
  support doc, then fold the resulting decision into the main doc.
- If an answer is still ambiguous or blocked after research, leave it in the
  questions doc with the remaining blocker stated clearly.
- Interweave new decisions into the existing relevant sections of the main doc
  instead of appending disconnected Q&A summaries.
- When new requirements are deduced from example IR, logs, or spike outputs,
  fold them into the relevant pipeline, pass-scope, test, or success-criteria
  sections of the main doc. Avoid creating a standalone "observations" section
  unless there is no natural existing section.
- When moving a completed TODO item into current state, link the code, test, or
  doc that implements the completed feature instead of only describing it.

## Scope

Prefer sandbox-local files for spike code, scripts, docs, and harnesses unless
the user explicitly asks to promote work into the main HEIR tree.
