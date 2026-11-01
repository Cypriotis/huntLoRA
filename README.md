<p align="center">
  <img src="assets/huntlora-emblem.jpg" alt="huntLoRA emblem" width="220">
</p>

<h1 align="center">huntLoRA</h1>

<p align="center">
  Exploring small language models for security investigation tool selection.
</p>

## At a glance

**huntLoRA is a controlled research study asking whether LoRA fine-tuning can
help a small language model choose the right investigation tool and supply the
right arguments for a synthetic Windows security incident.**

The project compares the original **FunctionGemma 270M** with the same model
plus a trained LoRA adapter. It is built for AI and security enthusiasts who
want to explore how a small model learns a focused security task, with an
explicit evaluation of both its successes and its mistakes.

## What it does

Given an incident's observed evidence and a catalog of available tools, the
model predicts **one next investigative tool call**. That means choosing both
which tool to use and the process ID or hostname it needs.

The choice follows the incident's unanswered investigative question. For
example, investigating a process's parent and child relationships calls for a
different tool than examining its command line or its current connections.

| Tool | What it would inspect | Argument |
|---|---|---|
| `get_process_tree` | Process relationships | `process_id` |
| `get_process_details` | Command line, executable path, and process identity | `process_id` |
| `get_network_connections` | Current process connections and remote peers | `process_id` |
| `get_windows_events` | Host event history and authentication activity | `hostname` |
| `get_persistence_entries` | Automatic launch entries and settings | `hostname` |

These are simulated tool definitions. The project generates and scores calls;
it does not execute investigation tools on a Windows host.

## Main objective

Measure whether supervised LoRA fine-tuning improves **complete-call accuracy**:
exactly one supported, schema-valid tool call with the preferred tool name and
all the expected arguments, including their types.

LoRA (Low-Rank Adaptation) trains a small set of additional parameters while
keeping the original model weights frozen. Both model versions use the same
incident inputs, tool definitions, generation settings, parser, and scoring
rules so their predictions can be compared directly. Tool choice, argument
matching, and schema validity are also measured separately.

## Preliminary results

A bounded pilot trained on **350 synthetic incidents** and evaluated three
predeclared LoRA configurations over three epochs each. The selected checkpoint
was configuration B, epoch 2: rank 8, learning rate 0.0002, and 368,640 trainable
parameters.

On the same **75 validation incidents**:

| Model | Complete calls matching the reference | Complete-call accuracy |
|---|---:|---:|
| Original FunctionGemma 270M | 1 / 75 | 1.33% |
| FunctionGemma 270M + selected LoRA adapter | 52 / 75 | 69.33% |
| Change | +51 / 75 | +68.00 percentage points |

These are measured local model results, not fixture scores. The checkpoint was
selected using this validation set, so these scores are preliminary and are
**not final held-out test results**. One training seed, a small synthetic corpus,
and related examples within scenario families limit what can be concluded.
The improvement does not establish reliability on real security incidents.

Full predictions, model weights, and machine-bound experiment artifacts remain
local and are excluded from this repository. Sanitized aggregate results are
published in the final pilot report below.

## Final held-out test results

The frozen comparison evaluated both model conditions on the same **75 test
incidents**, using the validation-selected B epoch-2 adapter.

| Model | Complete calls matching the reference | Complete-call accuracy |
|---|---:|---:|
| Original FunctionGemma 270M | 2 / 75 | 2.67% |
| FunctionGemma 270M + selected LoRA adapter | 51 / 75 | 68.00% |
| Change | +49 / 75 | +65.33 percentage points |

The 95% family-clustered interval for the change was **+45.33 to +84.00
percentage points**. Paired outcomes included 50 corrections and one regression.
Output validity contributed substantially: 66 baseline responses contained
multiple calls, while every adapter response contained one valid call.
This single-seed synthetic pilot does not establish production readiness or
better investigative reasoning.

See the [research report](reports/final-pilot/final_report.md),
[aggregate results](reports/final-pilot/aggregate_results.json), and
[reproduction requirements](reports/final-pilot/reproducibility.md).
Full incidents, preferred calls, raw predictions, model weights, and machine-bound
artifacts remain private. Publication does not change the frozen evaluation
source or rerun the test.

## Dataset and evaluation

The local corpus contains **500 synthetic Windows security incidents** across
**100 scenario families**, with five controlled variations per family. Each
incident has one policy-derived preferred tool call.

| Split | Incidents | Scenario families |
|---|---:|---:|
| Training | 350 | 70 |
| Validation | 75 | 15 |
| Test | 75 | 15 |

Families stay within a single split. Preferred calls, rationales, and split
metadata are kept out of model inputs. The preferred calls reflect a controlled
labeling policy; they are not independently expert-validated ground truth.
Prior author review of two test incidents, INC-249 and INC-264, is disclosed in
the experiment documentation; the test split should not be described as unseen
to every contributor.

The full dataset and its generation infrastructure remain local. The public
repository includes a **five-record preview**, one example for each tool:

- [Incident examples](examples/incidents.jsonl)
- [Tool definitions](examples/tools.json)
- [Example walkthrough and selection rationale](examples/README.md)

## Future work

Expand the dataset with **more unique and varied incident examples**, adding
new investigative situations beyond variations of existing scenario families.
The aim is to reduce reliance on familiar patterns and improve tool selection
when the model encounters an unfamiliar incident.

The longer-term research goal is confidence that the model can choose the
appropriate tool for an arbitrary incident encountered in the wild. More
examples alone cannot establish that confidence: it must be supported by
independent evaluation on unfamiliar, representative incidents.

## Explore the project

The implemented research workflow includes corpus auditing, model-input
inspection, native inference and scoring, base-model validation, LoRA training
and reload checks, a bounded validation-selected pilot, paired comparison
reports, and protocol locking with held-out access guards.

- [Technical workflow and setup](WORKFLOW.md) — requirements, commands, scoring,
  training, and experiment safeguards. Full-corpus operations require the local
  dataset; a fresh clone includes only the public preview.
- [Source code](huntlora/) — the research pipeline.
- [Tests](tests/) — public workflow checks using synthetic fixtures, with
  separately enabled native-model integrations.
- [Glossary](GLOSSARY.md) — experiment terminology and metric definitions.
- [Contributing](CONTRIBUTING.md) — contribution and data-quality guidance.
- [GitHub Issues](https://github.com/Cypriotis/huntLoRA/issues) — project tracking.
