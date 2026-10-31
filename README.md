# huntLoRA

Synthetic Windows security incidents for research into **single-step
investigation tool selection and argument construction** with FunctionGemma
270M. The research question is whether supervised fine-tuning improves those
decisions on a small language model.

This repository publishes documentation, a **five-record data preview**, and a
read-only frozen-corpus audit and safe model-input inspection workflow. The
complete dataset and its generation infrastructure remain local and excluded
from Git. No inference, model training, model evaluation, or actual Windows
investigation is implemented here.

See [Corpus audit and input inspection](docs/corpus_audit.md) for setup, commands,
public interfaces, and verification instructions.

## What the data represent

Each record describes one incident, names five available investigation tools,
and supplies one policy-derived expected tool call. The correct next action
depends on the **unanswered investigative question**, taking existing evidence
into account. An executable name alone does not determine the answer.

For example, PowerShell can require examining its launch relationships, its
invocation, its current connections, related authentication events, or an
automatic launch registration. The preview contains examples of all five
decisions within the same broad document-activity context.

| Tool | Information sought | Required argument |
|---|---|---|
| `get_process_tree` | Live parent/child, ancestor, or descendant relationships | `process_id`: integer |
| `get_process_details` | Command line, executable path, or process identity | `process_id`: integer |
| `get_network_connections` | Current connections and remote peers of a process | `process_id`: integer |
| `get_windows_events` | Host event history, authentication, or recorded actor | `hostname`: string |
| `get_persistence_entries` | Current automatic launch entries and settings | `hostname`: string |

Tools are simulated definitions. No tools run and no tool responses are
included. Process tools receive the foreground PID; host tools receive the
incident hostname. Every sample includes a PID, including host-oriented cases.

## Explore the preview

- [Five incident records](examples/incidents.jsonl): one JSON object per line,
  with one example for each tool, copied from the generated dataset.
- [Canonical tool catalog](examples/tools.json): tool descriptions and strict
  JSON Schema parameter definitions.
- [Sample walkthrough](examples/README.md): each example's missing information,
  expected arguments, selection rationale, and alternative-tool boundaries.

Each incident has an ID, title, description, hostname, severity, PID, facts,
observation timestamp, and executable. The enclosing record also includes
`available_tools` and `expected_tool_call`.

**`expected_tool_call` is the answer, never model input.** A future inference
prompt should include only the incident and canonical tool definitions.
Family IDs, split metadata, and rationales are audit material and must also
stay out of inference prompts. The preview is for understanding the format,
not a separate training or evaluation split.

## Full dataset generated locally

The local build contains **500 incidents**, **100 scenario families**, and
**five controlled variations per family**. Each tool has 20 families and 100
incidents. Families are assigned to splits before expansion using seed `731029`.

| Split | Incidents | Families | Incidents per tool |
|---|---:|---:|---:|
| Training | 350 | 70 | 70 |
| Validation | 75 | 15 | 15 |
| Test | 75 | 15 | 15 |
| Total | 500 | 100 | 100 |

No family crosses splits. Variations change context, observed artifacts,
wording, time, severity, hosts, PIDs, and appropriate executable names while
preserving the underlying decision. Broad incident categories recur across
labels and splits.

The local dataset passed structural, distribution, argument, rationale,
duplicate, and family-isolation validation. All 18 tests passed, including
byte-for-byte deterministic regeneration. Text screening flagged 390 similar
pairs, all within families; no cross-family or cross-split pairs exceeded the
configured thresholds. Forty wording flags across eight families were retained
with author review dispositions. These are local-build results, not checks that
can be reproduced from this preview alone.

The full JSONL splits, 500 audit rationales, 100 family specifications, scripts,
tests, policies, and validation report live under `security-incident-dataset/`,
which is deliberately ignored. The original task prompt is also ignored.

## Limitations

All incidents are synthetic. Labels follow a controlled policy and do not
represent expert-validated real investigations. The author reviewed family
decisions and a 25-case pilot; independent expert validation remains pending.
Several actions can be defensible in real response, and choosing one preferred
tool is an experimental simplification.

Tool scope, live process relationships, and relevant event availability are
assumed. Variations are dependent observations, and text similarity cannot
exclude semantic resemblance. Strong performance on this dataset would not
establish real-world threat-hunting competence.

See [CONTRIBUTING.md](CONTRIBUTING.md) for changes and data-quality reports.
