# Frozen-corpus audit and input inspection

Issue #1 supplies a read-only audit of the existing local corpus and a model-input
projection. It does not generate data, assign splits, execute investigation tools,
format FunctionGemma conversations, or run models.

Use Python 3.11 or newer. From the project root, with an explicit Python 3
interpreter (the workstation's default `python` may resolve to Python 2.7):

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m huntlora audit
.venv/Scripts/python.exe -m huntlora inspect --split train --incident-id INC-001
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Inspection requires an ID in the requested frozen split; it does not fall back
to another record. Select a training record for development inspection. The
75 test records receive mechanical audit checks, without printing their narratives
or using them to guide model development.

The default dataset location is `security-incident-dataset/`, relative to the
project root. Override it explicitly; absolute dataset paths are also supported:

```powershell
.venv/Scripts/python.exe -m huntlora --project-root C:/research/huntLoRA --dataset local/frozen audit
```

The workflow requires `data/{train,validation,test}.jsonl`,
`data/label_rationales.jsonl`, `data/split_manifest.json`,
`scenarios/scenario_families.json`, `configs/incident.schema.json`, and
`configs/tools.json`. The project's `examples/tools.json` is the authoritative
published catalog. There is no fallback to `examples/incidents.jsonl` or data repair.
Errors print to stderr with a nonzero exit code and no partial stdout result.

`audit_dataset(project_root, dataset_path)` returns a JSON-compatible report or
raises `ValueError`. It validates 500 unique incident IDs, 100 families, five
distinct variation indices per family, 350/75/75 records, 70/15/15 families,
100 incidents per tool overall, 70/15/15 per tool across splits, authoritative
membership, and zero cross-split family overlap. The local record schema and
canonical tool parameter schemas validate records and reference calls, including
strict types, argument keys, and exact incident PID or hostname values. Labels,
questions, justifications, and alternative rationales must agree with family
metadata. The family source must match the manifest's recorded SHA-256.
Catalog comparison preserves JSON value types and list order, ignoring whitespace
and object-key order. Date-time validation requires the declared `jsonschema[format]`
dependency; a missing date-time checker stops the audit explicitly.

The report includes raw source SHA-256 checksums, a catalog checksum, counts,
and schema/label-metadata status. The membership checksum hashes the UTF-8 compact
JSON encoding of sorted `(incident_id, family_id, split, variation_index)` tuples.
Raw hashes detect byte changes; the membership hash identifies assignments
independently of evidence wording. Comparing retained hashes across audits is
necessary to detect historical changes; the audit does not carry an external
trusted checksum baseline for the private corpus.

`build_model_input(record, catalog)` takes a record and the verified canonical
catalog. It returns only `incident` and `tools`. The incident field allowlist is
`incident_id`, `name`, `description`, `hostname`, `severity`, `process_id`, `facts`,
`observed_at`, and `executable`. Values must have context-compatible types;
nested metadata objects cannot pass through text or fact fields. Unknown incident
fields and all enclosing label/audit fields are excluded. Only available tool
definitions are included, in catalog order; unknown, duplicate, or empty tool
references fail. Returned objects are independent copies.

The builder never reads `expected_tool_call`. That call remains unchanged in the
source record for later supervised-target or evaluation use. No rationale,
family, split, or evaluation metadata is part of the projection. The inspection
command audits the entire corpus before printing only the projection. Native
FunctionGemma messages and token-level invariance belong to Issue #2.

To retain reports or inspected input, redirect stdout only to an ignored local
artifact directory such as `artifacts/`. Do not commit source data, rationales,
inspected records, or generated reports.

The committed tests use synthetic fixtures, the public catalog, and a schema
fixture; the private corpus is not required. Fault cases mutate temporary files.
They exercise the public audit, input builder, and CLI, including forbidden-field
invariance and source preservation. To run the existing private validator and
18 tests, first copy the complete local dataset to a temporary directory and run
its documented commands there. Its validator writes a report and its tests
exercise generation in temporary directories; do not run generation over the
original source. Compare original file hashes before and after verification.

Schema checks, metadata agreement, and checksums do not prove semantic label
correctness or independent expert validation. Text that already embeds a label
inside an allowed evidence string cannot be removed by field allowlisting.
The original synthetic-data limitations and prior author test-set exposure
disclosure remain applicable.
