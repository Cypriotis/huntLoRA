# Issue tracker: GitHub

Issues and specs live in GitHub Issues in Cypriotis/huntLoRA.
Use the gh CLI and explicitly target this repository.

## Conventions

- Verify the target with gh repo view before the first issue creation.
- Read issues with gh issue view, including their body, labels, and comments.
- List and filter issues with gh issue list.
- Create issues with gh issue create --repo Cypriotis/huntLoRA.
  For multiline bodies, write a temporary UTF-8 file and use --body-file.
- Apply and remove labels with gh issue edit.
- Record an explanation before closing an issue.
- Prefer native sub-issues and blocking dependencies when supported.
  Otherwise use Part of #N and Blocked by: #N references in the issue body.
- Never create project issues in the skills publisher's repository.

## Pull requests as a triage surface

PRs as a request surface: no.

## Publishing and reading

When a skill says to publish to the issue tracker, create a GitHub issue.
When a skill says to fetch a ticket, read the corresponding GitHub issue.

Issue readiness does not override the project's design-only execution boundary.
