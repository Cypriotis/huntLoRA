# Contributing

The published repository contains a small data preview and documentation.
The complete dataset and generation infrastructure are intentionally ignored.
Do not force-add those files without an explicit decision to publish them.

For a data-quality issue, include the incident ID, the evidence you consider
inconsistent, the preferred alternative tool, and the missing fact that tool
would answer. Explain whether the issue concerns schema validity, tool scope,
label ambiguity, technical plausibility, or information leakage.

For sample changes:

1. Preserve the record format and canonical tool names.
2. Ensure expected arguments exactly match the incident PID or hostname.
3. Keep a single identifiable immediate information gap.
4. Update the sample walkthrough with the rationale and plausible alternatives.
5. Keep all content synthetic and omit credentials or real incident details.

The preview should continue to contain five examples, one per tool. Do not
describe automatic validation or author review as independent expert approval.
Report only checks actually performed. If modifying the local full dataset,
run its generator, validator, and tests as documented in its local README.
