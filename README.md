# huntLoRA

Synthetic Windows security incidents for research into **single-step
investigation tool selection and argument construction** with FunctionGemma
270M. The research question is whether supervised fine-tuning improves those
decisions on a small language model.

This repository publishes documentation, a **five-record data preview**, and a
read-only frozen-corpus audit, safe model-input inspection, and a bounded native
FunctionGemma scored dry-run, validation, train-only LoRA smoke, and offline paired
comparison workflow. The complete dataset and
its generation infrastructure remain local and excluded
from Git. The dry-run supports controlled fixture outputs and an explicitly
selected original-model diagnostic on five training records. Full pilot training,
final-test inference, and actual Windows investigation
are outside the implemented workflow. The untouched-base validation command
evaluates the existing 75 validation incidents through that same runner.

Project notes under `docs/` are local and ignored. The commands below describe
the public workflow.

## Corpus audit and native scored dry-run

Use Python 3.11 or newer in a local environment. On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m huntlora audit
.venv/Scripts/python.exe -m huntlora inspect --split train --incident-id INC-001
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The complete local dataset is required for the audit and CLI operations; unit
tests use synthetic fixtures. Override its project-relative path with global
`--project-root` and `--dataset` arguments before the subcommand. No preview
fallback, label repair, split reassignment, or source mutation is performed.

For the native workflow, install the pinned Windows CUDA runtime, obtain access
on the [official model page](https://huggingface.co/google/functiongemma-270m-it),
and authenticate locally. Model terms are never accepted automatically.

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-inference.txt
.venv/Scripts/hf.exe auth login
.venv/Scripts/python.exe -m huntlora dry-run --source fixture --responses tests/fixtures/native_predictions.json --output artifacts/issue2-fixture
.venv/Scripts/python.exe -m huntlora dry-run --source model --output artifacts/issue2-model
```

Both commands use the actual pinned native tokenizer/template. The fixture
responses are independently authored test outputs, unrelated to selected
incidents' labels; fixture scores are not model measurements. The real source
loads unchanged, unquantized `google/functiongemma-270m-it` weights at revision
`39eccb091651513a5dfb56892d3714c1b5b8276c`, with no adapter. Each command selects
the lowest incident ID per preferred tool from the training split and executes
them in ascending incident-ID order. This five-record diagnostic is not a
validation or final-test score.

## Untouched-base validation

After installing the pinned inference requirements and authenticating locally:

```powershell
.venv/Scripts/python.exe -m huntlora validate --output artifacts/baseline/validation/base-001 --local-files-only
```

This evaluates **all 75 frozen validation incidents**, in ascending incident-ID
order, with the original model and no adapter by default. It reuses the dry-run
input adapter, native tokenizer/template, generation, parser, and strict scoring.
The default conditions remain CUDA bfloat16, eager attention, dynamic cache,
disabled compilation, seed 0, greedy decoding, 128 maximum new tokens, and a
4096-token input limit. It never uses the test split for inference or repairs or
retries a malformed prediction. The corpus audit still performs mechanical
integrity checks on the existing complete corpus without exposing test content
to the model or using it for development.

The existing training dry-run also executes its selected records in ascending
incident-ID order; fixture responses must follow that execution order.

Each fresh output directory retains:

- `predictions.jsonl`: one record per incident, raw tokens/text, prompt/catalog
  hashes, separate reference call, parsed call, original error diagnostics,
  independent failure flags, token counts, latency, and configuration identity.
- `run.json`: frozen configuration, implementation/input/template/source hashes,
  model/tokenizer revisions, device/precision/package settings, incident IDs,
  run ID, attempted/completed counts, UTC start/end timestamps, and status.
- `metrics.json`: full-denominator counts/rates/percentages, per-preferred-tool
  results, confusion matrix, mutually exclusive outcomes, and median/p95 latency.
- `report.md`: a human-readable summary of the measured results and limitations.

The confusion matrix keeps a single supported call in its tool column even when
its arguments are schema-invalid; unknown/unavailable/missing/multiple/malformed
calls use `<invalid>`. Independent diagnostic flags are retained alongside one
exclusive outcome: output truncation, structural/availability/schema error,
incorrect tool, incorrect arguments, or correct. Wrong-tool outputs can still
earn unconditional argument-match credit. All 75 incidents remain in denominators.

P95 uses the nearest-rank definition: sorted latency at `ceil(0.95 * n)`. Median
uses the middle value or the mean of the two middle values. Timing synchronizes
CUDA around generation, excludes loading/formatting/parsing/scoring, and includes
first-call effects because no warmup is performed. Fixture timings remain null.

An interrupted run retains its partial prediction file and a failed manifest,
without official metrics. An abruptly killed process can leave a `running`
manifest; that is incomplete and never an official evaluation. There is no
resume or partial merging. A full restart needs a new directory and the same
configuration, code/data/template identities, and entire incident membership:

```powershell
.venv/Scripts/python.exe -m huntlora validate --output artifacts/baseline/validation/base-002 --local-files-only --restart-from artifacts/baseline/validation/base-001
```

Changed settings require a distinct new run, rather than a purported restart.
Completed runs cannot be overwritten or used as restart inputs.

The same configurable loader also accepts `--adapter PATH` for a later, already
saved LoRA adapter, after `pip install -r requirements-adapters.txt`. This applies
the adapter for inference only, without merging or training, and records its
checksum. The saved `adapter_config.json` must bind `base_model_name_or_path` and
`revision` to the same pinned base model, and the weights must be in
`adapter_model.safetensors`. Adapter loading uses pinned PEFT/Accelerate and the
identical runner and scorer. Issue #3's real measurement uses **no adapter**.

CUDA with bfloat16 is the default. An unavailable device fails explicitly;
`--device cpu` is an explicit alternative using float32, never an automatic
fallback. Generation is greedy with seed 0, one beam, and `--max-new-tokens 128`
by default. Inputs exceeding `--max-input-tokens 4096` or the model's context
capacity fail without truncation. There are no prediction retries.
The verified Windows path uses eager attention, a dynamic cache, disabled
automatic compilation, and explicit greedy-generation overrides. Tokenizer
loading resolves the pinned local snapshot and leaves its original regex intact;
this avoids unrelated Mistral metadata/regex handling in Transformers 4.57.3.

Every attempt needs a fresh directory inside ignored `artifacts/`. `run.json`
distinguishes `blocked` preflight, `failed` infrastructure attempts, and completed
runs. `predictions.jsonl` retains raw token IDs/text, prompt identities, reference
calls outside the prompt, parsed calls, schema errors, independent match flags,
token counts, and generation latency. Failed attempts retain partial output;
restart in a new directory rather than resuming or merging attempts. Latency
covers synchronized generation only, excludes loading/formatting/scoring, and
includes first-call effects because no warmup is performed.

The parser accepts one complete native function call plus native terminal
framing. It preserves extracted arguments on schema failure; it never coerces
PIDs, fills arguments, or selects a call from multiple outputs. Tool-choice,
unconditional typed argument exact-match, schema validity, and complete-call
match remain separate. Every record contributes to the denominator, including
malformed predictions. Generation-budget exhaustion cannot earn complete-call
credit.

Inference uses only developer/user turns, allowlisted incident context, and
unchanged available tool definitions in canonical order. Supervised rendering
accepts an explicit separate target and adds exactly one native assistant call;
it does not train a model. Formatting follows Google's
[function-calling guide](https://ai.google.dev/gemma/docs/functiongemma/function-calling-with-hf)
and [supervised conversation example](https://ai.google.dev/gemma/docs/functiongemma/finetuning-with-functiongemma).

Unit workflow tests label their external tokenizer contract double explicitly;
they do not establish actual native-format correctness. To run the integration
checks after the pinned assets are cached:

```powershell
$env:HUNTLORA_NATIVE_TESTS = '1'
.venv/Scripts/python.exe -m unittest discover -s tests -p test_native.py -v
$env:HUNTLORA_MODEL_TESTS = '1'
.venv/Scripts/python.exe -m unittest discover -s tests -p test_native.py -v
```

Actual asset and real-model integration checks are skipped by default, and
explicitly enabled checks fail on unavailable assets. A blocked download is not
a successful template check or model inference. Keep all prompts, predictions,
and reports local; they can contain private dataset content. Mechanical checks
and diagnostic scores do not establish semantic label correctness.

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

## Train-only LoRA learning and persistence smoke

Install the training requirements after the inference setup above. Cache the
pinned model/tokenizer first; smoke workers run offline and require existing
model access and local files.

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-training.txt
.venv/Scripts/python.exe -m huntlora.training_smoke --output artifacts/training_smoke/smoke-001
```

This selects five existing training incidents, one per canonical tool, using
selection seed 0. It reads training records and mechanical membership sidecars;
it never opens validation/test incident files. The default configuration is
rank 8, alpha 16, dropout 0, `q_proj` and `v_proj` (verified linear modules in
the actual architecture), AdamW Torch, learning rate 0.0002, batch size 1,
accumulation 1, maximum sequence length 1024, 10 optimizer steps, and seed 0.
Base and adapter use unquantized CUDA BF16, with eager attention, no gradient
checkpointing, and no compilation. There is no sweep or checkpoint selection.

Optional `--config settings.json` accepts `SmokeConfig` field overrides;
`--project-root`, `--dataset`, and `--cache-dir` select local paths. The bounded
interface accepts 2–5 training incidents and 1–20 optimizer steps. Precision
is CUDA BF16 or an explicitly declared CPU float32 diagnostic. Output must be
inside ignored `artifacts/` and must not already exist. This is a reusable
training primitive, with smoke scope enforced by this runner.

Examples reuse the pinned native tokenizer, incident allowlist, canonical tool
resolution and inference prompt. Exactly one existing preferred assistant call
is appended as the supervised target. The pinned template lacks generation
mask tags, so explicit labels ignore the entire prompt and padding (`-100`)
and supervise the native assistant completion, including its terminal
`<start_function_response>` stop token (ID 50). This marker comes from the
native template; no tool execution or response message is added. Both text
and token prefixes must match the inference prompt; overflow is rejected.
The actual TRL batch is checked against those labels before optimization.

The run records selected IDs, source/catalog/template hashes, input/target
lengths, configuration, package versions, parameter counts, finite gradient
checks, per-step loss/LR, duration, and peak CUDA allocated/reserved memory.
Teacher-forced loss is target-token-weighted cross entropy on the same training
subset in evaluation mode before and after optimization. It must decrease,
at least one adapter tensor must change, and every frozen base fingerprint
must remain identical. A lower loss establishes learning on these examples;
it does not establish generalization or a held-out accuracy improvement.

The training worker records greedy predictions and last-prompt-token logits,
saves an adapter-only PEFT checkpoint bound to the original model revision,
and exits. A separate Python process loads the original base plus saved
adapter through the existing inference loader, without importing TRL or the
optimizer/trainer module.
It requires exact adapter tensors/shapes/dtypes, an active unmerged adapter,
identical generation settings and greedy token IDs, and finite logits within
predeclared `atol=0.05`, `rtol=0.02` on one fixed training prompt. Both sets of
predictions pass through the shared runner and parser. Tolerances accommodate
BF16 arithmetic; cross-device/software determinism is not guaranteed.

Artifacts include `run_manifest.json`, `training_metrics.json`,
`training_log.jsonl`, `adapter/`, `before_save_logits.safetensors`, both scored
prediction directories, `reload_verification.json`, worker console logs, and
`report.md`. Failures retain their stage/category and partial evidence; no
completed result is claimed after a failed training or reload check. These
local artifacts can contain incident context and labels and remain ignored.
Abruptly killed processes can leave an incomplete `running` manifest.

Ordinary tests use tiny initialized architecture fixtures and real PEFT/TRL
when training dependencies are installed. Real native masking and end-to-end
training are separately opt-in; each full integration execution needs a new ID:

```powershell
$env:HUNTLORA_TRAINING_TESTS='1'
.venv/Scripts/python.exe -m unittest discover -s tests -p test_training.py -v
$env:HUNTLORA_LORA_TESTS='1'
$env:HUNTLORA_LORA_RUN_ID='integration-001'
.venv/Scripts/python.exe -m unittest discover -s tests -p test_training_smoke.py -v
Remove-Item Env:HUNTLORA_LORA_TESTS
```

Training format and masking decisions follow the [Google fine-tuning guide](https://ai.google.dev/gemma/docs/functiongemma/finetuning-with-functiongemma),
[pinned native template](https://huggingface.co/google/functiongemma-270m-it/blob/39eccb091651513a5dfb56892d3714c1b5b8276c/chat_template.jinja),
[TRL 0.25.1](https://huggingface.co/docs/trl/v0.25.1/sft_trainer), and
[PEFT 0.18.0 precision guidance](https://huggingface.co/docs/peft/v0.18.0/developer_guides/troubleshooting).

## Offline paired comparison (Issue #5)

Compare completed runs without loading models or running inference:

```powershell
.venv/Scripts/python.exe -m huntlora compare `
  --baseline artifacts/baseline/validation/untouched-base-v1-001 `
  --finetuned artifacts/selected-adapter/validation/complete-run `
  --records security-incident-dataset/data/validation.jsonl `
  --families security-incident-dataset/data/label_rationales.jsonl `
  --output artifacts/comparison/validation-001
```

The tuned path above is a placeholder: Issue #4 produced training-only smoke
predictions, not a comparable validation run. A genuine paired validation
comparison remains pending. Do not use test inference to debug this workflow.

The Python boundary is `huntlora.comparison.compare_runs(baseline_run,
finetuned_run, records_path=..., family_metadata_path=..., catalog_path=...,
output_dir=...)`. Paths identify existing shared-runner directories containing
`run.json` and `predictions.jsonl`. The CLI writes only to a new ignored
`artifacts/` directory and never overwrites a previous comparison.

Both arms must cover exactly the frozen split, match by incident ID, and retain
the runner's ascending ID order. The authoritative ticket explicitly rejects
changed order, even where ID sets agree. Comparison rejects incomplete attempts,
duplicates, changed labels, prompts, tools, tokenizer, parser/scorer or decoding
conditions, missing adapter identity, and recorded fallbacks/repairs. It checks
source and configuration checksums, prompt text and tokens, and frozen split and
family provenance. Unsigned local artifacts establish recorded provenance, not
tamper-proof authenticity. Hardware mismatches produce separately reported
latency, without a controlled speed claim; precision/decoding mismatches reject
the accuracy comparison. The existing runner's validity and argument scoring
rules, including truncation handling, are reused unchanged.

Outputs are `comparison.json` (counts, rates, percentages, changes, per-tool
results, confusion matrices, run configurations and checksums),
`paired_outcomes.jsonl` (all incident IDs, family IDs, expected calls and both
full predictions), `uncertainty.json`, and `comparison.md` (research report).
All four paired groups retain every incident. Error flags overlap and remain
separate from paired groups; selected examples come directly from saved outputs.
Two controlled-source runs are supported and labeled as fixtures throughout the
human report; mixing fixtures with model predictions is rejected.

The predeclared default interval is a 95% paired family-cluster percentile
bootstrap: sample F complete families with replacement, retaining both arms and
all five incidents per sampled family. Use 10,000 replicates, seed 731029,
Python `random.Random` (MT19937), sorted family IDs, and linearly interpolated
2.5th/97.5th percentiles at `(B - 1) * q`. Effects are fine-tuned minus baseline
in absolute percentage points. Incomplete or missing families fail explicitly;
there is no independent-incident fallback. The Python API permits an explicitly
recorded seed/replicate declaration; lock these before final test scoring.

Exact two-sided McNemar uses twice the lower binomial tail at p=0.5, capped at
one, with p=1 for zero discordance. It is exploratory: incident pairs within a
family are dependent, so its p-value is **not family-adjusted**. The interval
assumes independent, exchangeable families; 15 validation/test families limit
precision and coverage. A degenerate empirical interval does not eliminate
population uncertainty. Neither estimator establishes real-world generalization
or repeatability across training seeds. The
[statsmodels exact McNemar definition](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html)
and [SciPy bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
describe the underlying binomial and percentile procedures; resampling here is
explicitly at the family level and uses only the standard library.

Run the public reporting contract tests (synthetic fixtures only):

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_comparison.py -v
```

Reports disclose synthetic policy-derived labels, the single-seed pilot,
correlated families, lack of independent expert or real-world validation, and
prior author review of frozen-test incidents INC-249 and INC-264. Improvements
may reflect syntax or argument generation and do not demonstrate better
investigative reasoning. No improvement is assumed.

## Bounded validation-selected LoRA pilot (Issue #6)

The pilot extends the existing native supervised trainer and shared evaluator.
It requires a completed untouched-base validation run and a successful train-only
learning/save/reload smoke run. It uses all 350 training records, one seed, and
at most three predeclared configurations. Every full epoch saves an adapter and
starts a fresh inference process on all 75 validation incidents. No pilot code
opens the held-out incident file, and no investigation tools execute.

Freeze a fresh experiment before training (paths below refer to existing local
prerequisite evidence):

```powershell
.venv/Scripts/python.exe -m huntlora.pilot --freeze --output artifacts/bounded_pilot/pilot-v1-001 --baseline artifacts/baseline/validation/untouched-base-v1-001 --smoke artifacts/training_smoke/issue4-native-lora-002 --settings configs/bounded_pilot_v1.json
.venv/Scripts/python.exe -m huntlora.pilot --output artifacts/bounded_pilot/pilot-v1-001
```

The versioned settings declare A (rank 8, LR 1e-4), B (rank 8, LR 2e-4), C
(rank 16, LR 1e-4), in that order, each for three epochs. Alpha is twice rank;
dropout 0; q_proj/v_proj; AdamW; constant schedule; batch/accumulation 1/1;
unquantized CUDA BF16; maximum supervised length 1024. The base/tokenizer are
the same pinned revision used by the preceding issues. Full loss masking,
gradient audits, and base-weight fingerprints remain enabled.

`experiment_config.json` resolves dataset, implementation, package, prerequisite,
and input identities before execution; `experiment_manifest.json` records its
canonical SHA-256. Any changed dependency, implementation, prerequisite, or
train/validation source invalidates execution. Do not alter candidates after
observing results. The historical test checksum comes from prior audit evidence
and is not rechecked by opening the test file. Source schemas and split assignments
are read-only. Complete-corpus reauditing is intentionally outside this workflow.

Selection ranks integer complete-call counts out of 75, then cumulative
optimizer steps, trainable parameters, and frozen configuration order. All
declared configurations and epochs must complete. The selected adapter is a
byte-verified copy of the actual winning epoch, with the original retained.
A fresh process loads it against the pinned base and verifies active, unmerged,
exact adapter tensors and identical greedy predictions on all validation inputs.
The existing paired-reporting workflow compares it with the original baseline.

Every epoch retains raw predictions, metric counts/percentages, per-tool metrics,
error counts, and median/p95 latency. Training logs retain per-step gradients,
loss, epoch, and LR; configuration manifests include parameters, versions, GPU,
precision, masking lengths, loss, steps, and peak memory. The final selection
summary exposes every ranking key, and `selection_report.md` includes the frozen
plan, all candidate metrics, comparison, persistence, failures, and limitations.

Infrastructure failures stop the pilot and preserve evidence. No automatic
resume, partial-evaluation merging, precision changes, or configuration exclusion
is supported. Use a new experiment directory for a documented identical restart;
retain all earlier attempts. Malformed model outputs count as failures without
retry or repair. A negative validation result is valid. Validation-based selection
is exploratory and cannot establish generalization or performance across seeds.
All data, weights, and generated results stay ignored; only settings/source/tests
and appropriate documentation belong in Git.

Run the public pilot contracts with
`.venv/Scripts/python.exe -m unittest discover -s tests -p test_pilot.py -v`.
Controlled checkpoints and tiny-model optimization in these tests are software
verification, not measured FunctionGemma outcomes.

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

## Experiment freeze and held-out guards (Issue #7)

The protocol lock reuses the bounded pilot configuration, integer-count selection
rule, original checkpoint hashes, historical corpus audit, and Issue #5 metrics.
It does not require validation improvement over the original model.

Verify prerequisites without inference:

```powershell
.venv/Scripts/python.exe -m huntlora.freeze check-pilot --pilot artifacts/bounded_pilot/pilot-v1-001
```

Commit the final guard implementation before creating an official freeze:

```powershell
.venv/Scripts/python.exe -m huntlora.freeze create --pilot artifacts/bounded_pilot/pilot-v1-001 --output artifacts/experiment_freeze/freeze-v1-001
.venv/Scripts/python.exe -m huntlora.freeze verify --manifest artifacts/experiment_freeze/freeze-v1-001/freeze_manifest.json
```

`verify` is read-only and returns a nonzero exit status for BLOCKED. It checks
schema, manifest and evidence hashes, dataset/split provenance, selected adapter,
selection rule, software, inference settings, and committed implementation.
The historical audit supplies test identity; test assets are hashed as opaque
bytes, never parsed during freeze creation or verification. Reports contain no
held-out calls or rationales. A missing prerequisite produces a BLOCKED report
without inventing a lock. Choose a new directory/experiment identity after any
failed or completed freeze; existing directories are never overwritten.

The four lock artifacts are `freeze_manifest.json`, `freeze_integrity.json`,
`selection_verification.json`, and `readiness_report.md`. Canonical UTF-8 JSON
and SHA-256 detect local changes. Exclusive directory creation prevents overwrite;
the integrity marker is written last, so interrupted creation stays invalid.
These unsigned files establish auditability, not tamper-proof authenticity.
Source commits and generated artifacts remain separate to avoid a circular SHA.

The shared `run_evaluation` API checks model records against protected training
and validation content, rather than trusting a caller's split string. A held-out
request needs `freeze_manifest`, `experiment_id`, and the exact frozen
`records_path`, plus `provenance={'split': 'test', 'audit': <frozen audit>}`.
Preflight verifies both untouched-base and selected-adapter conditions with
identical template, tokenizer, tool catalog, generation, precision, device,
measurement, parser and scoring settings. It then requires the entire frozen
test corpus in the established order. Fixture-only alternate corpus roots are
available for controlled-output tests, and cannot redirect real inference.
The development `validate` and `dry-run` commands check historical corpus hashes
without parsing held-out incidents; test inspection is disabled in `inspect`.

Saved held-out comparisons also require `--freeze-manifest` and `--experiment-id`.
They check both arms against the same lock and official attempt ledger before
opening predictions or test records. Family-bootstrap settings are frozen.
Issue #7 adds no paired-test execution command; Issue #8 remains separate.

Official attempts are recorded outside the immutable lock under
`artifacts/test_attempts/<protocol-content-hash>/<arm>/`. Renaming a freeze cannot
permit a second completed run with the same protocol. Creating a lock after any
official attempt requires `--exposure-disclosure` and records all prior attempts.
Every attempt
has an exclusive identity and an appended terminal outcome. Malformed outputs
remain scored failures without repair or retry. Infrastructure failures retain
partial diagnostics; an explicit `restart_from` must name the latest incomplete
whole attempt with identical configuration. OS file locks release on process
termination, and ledger records are published atomically without overwrite.
Interrupted predecessors remain
incomplete, predictions are never combined, and a completed arm cannot rerun.
A settings change requires a new protocol and disclosure of test exposure.
Incomplete/unregistered arms cannot produce an official paired comparison.
Direct Python edits or manual modification of unsigned artifacts remain outside
this discipline; supported CLI/API paths fail closed.

Fixture verification:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_freeze.py -v
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m mypy huntlora --ignore-missing-imports
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for changes and data-quality reports.

## Completed final paired pilot (Issue #8)

The frozen original-base versus selected-LoRA evaluation completed on all 75 test incidents. Complete-call accuracy was 2/75 (2.67%) versus 51/75 (68.00%), a +65.33 percentage-point change; the 95% family-clustered interval was +45.33 to +84.00 points. Output validity contributed substantially: 66 baseline responses contained multiple calls, while all adapter responses contained one valid call. This is a single-seed synthetic pilot, not evidence of production readiness.

See the [research report](reports/final-pilot/final_report.md), [aggregate results](reports/final-pilot/aggregate_results.json), and [reproduction requirements](reports/final-pilot/reproducibility.md). Full incidents, preferred calls, raw predictions, model weights and machine-bound artifacts remain private. This later publication does not change the frozen evaluation source or rerun the test.
