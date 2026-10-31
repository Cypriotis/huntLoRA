# Domain Docs

## Read before exploring

Read the root GLOSSARY.md and relevant decisions in docs/adr/.
If either is absent, proceed without creating placeholders.
Create glossary entries and ADRs lazily when decisions warrant them.

Read docs/experiment_design.md and the relevant specification for
confirmed experiment decisions and execution constraints.

## Layout

This is a single-context project:

- GLOSSARY.md contains domain terminology.
- docs/adr/ contains architectural decision records when needed.

## Consumer rules

Use glossary terms consistently in specifications, tickets, and code.
Surface conflicts with existing ADRs rather than silently overriding them.
Keep implementation details out of the glossary.
Preserve the frozen dataset, split assignments, and existing Git state.
The current experiment is design-only until the user explicitly authorizes implementation.
