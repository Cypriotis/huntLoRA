# FunctionGemma experiment ticket plan

Status: user-approved breakdown published as GitHub issues #1–#8 in
Cypriotis/huntLoRA. All issue bodies, ready-for-agent labels, and native blocking
relationships have been verified against the approved drafts. T1–T8 remain
local planning identifiers; the publication table below records their issue
identifiers. No parent issue or separate specification issue was created.

Source: the agreed FunctionGemma experiment specification, confirmed design
interview, and project glossary. This plan does not authorize implementation.
Creating or labeling tickets does not lift the design-only boundary.

## Shared requirements for every published ticket

Include these constraints in each issue so it can stand alone:

- Execution requires a later user instruction; the current task is planning.
- Preserve the existing 500 incidents, preferred calls, 100 scenario families,
  five variations each, and 350/75/75 assignments byte-for-byte. Never use the
  five public preview incidents as the experiment corpus.
- Use the unchanged published canonical tools and the agreed glossary. No
  investigation function executes. Do not expose evaluator or audit metadata
  as model input, train on validation/test, or use test outcomes for development.
- Preserve Git state and ignore protection. No staging, commit, push, dataset
  publication, credentials, or model/result publication is implied.
- Report actual checks and blockers; fixtures and smoke tests are not measured
  model outcomes. Use the approved public-workflow testing boundary, with a
  focused native-template and supervised-loss integration check when relevant.

No prefactoring ticket is needed: there is no existing experiment implementation
to refactor. Each ticket produces a verifiable workflow rather than a standalone
layer. Titles, descriptions, and acceptance criteria below are the issue drafts;
The planning blockers below map directly to verified native issue relationships.

## Published tickets

| Planning ID | GitHub issue | Blocked by |
|---|---|---|
| T1 | [#1: Frozen corpus and safe input](https://github.com/Cypriotis/huntLoRA/issues/1) | None |
| T2 | [#2: Native scored dry-run](https://github.com/Cypriotis/huntLoRA/issues/2) | #1 |
| T3 | [#3: Base validation](https://github.com/Cypriotis/huntLoRA/issues/3) | #2 |
| T4 | [#4: LoRA smoke test](https://github.com/Cypriotis/huntLoRA/issues/4) | #2 |
| T5 | [#5: Paired reports and uncertainty](https://github.com/Cypriotis/huntLoRA/issues/5) | #2 |
| T6 | [#6: Bounded training and selection](https://github.com/Cypriotis/huntLoRA/issues/6) | #3, #4 |
| T7 | [#7: Protocol lock and test guards](https://github.com/Cypriotis/huntLoRA/issues/7) | #5, #6 |
| T8 | [#8: Final paired test and report](https://github.com/Cypriotis/huntLoRA/issues/8) | #7 |

The publication receipt is in functiongemma_tickets_published.json alongside
this plan. It records issue URLs, blocker identifiers, body hashes, the approved
plan checksum before these publication notes, and verification results.

## T1: Audit the frozen corpus and inspect leak-free model input

### What to build

Let a researcher point the experiment at the existing local dataset and obtain
a read-only audit plus an inspection of the permitted incident/tool input.
An absent or inconsistent full dataset must stop the workflow clearly, without
replacement data or preview fallback.

### Acceptance criteria

- [ ] Configurable project-relative dataset resolution consumes the existing
  frozen split files and authoritative family metadata without splitting again.
- [ ] The audit verifies 500 unique incidents, 100 families, five variations per
  family, 350/75/75 split counts, 100 examples per tool overall, the expected
  per-split tool counts, and zero cross-split family overlap.
- [ ] Published and local tool catalogs must agree exactly. Missing data,
  catalog mismatches, invalid reference arguments, and missing audit membership
  produce explicit failures rather than automatic repair.
- [ ] The audit records source and membership hashes, catalog checksum, count
  results, and schema/label-metadata validation status without claiming semantic
  correctness. Original bytes are unchanged.
- [ ] Input inspection exposes only the incident and available full tool
  definitions in canonical order. Preferred calls and audit metadata remain
  evaluator-only. Unavailable or unknown tool references fail appropriately.
- [ ] Behavioral tests cover valid input, missing/corrupt assets, preview
  rejection, catalog drift, family overlap, and forbidden prompt fields.
- [ ] Existing validation and tests run where available using isolation when
  needed to prevent source mutation; results and unavailable checks are reported.

### Blocked by

None. This is the first technical frontier after implementation authorization.

## T2: Produce a native FunctionGemma scored dry-run

### What to build

Carry permitted incident input through the real pinned FunctionGemma template
and a controlled prediction source into retained raw output and exact-call
scores. Establish the shared workflow that both real model arms will use.
The dry-run is explicitly fixture-driven, not a baseline measurement.

### Acceptance criteria

- [ ] Verify the model's immutable revision, native function-call grammar,
  required developer instruction, processor/tokenizer, and compatible packages
  against primary references and actual assets. No invented JSON-only protocol.
- [ ] Inference renders only developer/user input and available tool schemas.
  Supervised rendering adds exactly one native assistant tool-call target.
- [ ] Token-invariance tests prove preferred calls, rationales, and family/split
  metadata cannot affect inference tokens; incident facts and available tool
  definitions do affect them. Reject silent truncation.
- [ ] Controlled raw native predictions pass through the public workflow into
  raw token/text artifacts, structural extraction, schema statuses, specific
  errors, and scores. Preserve extracted calls even when argument validation
  fails; never repair predictions or coerce argument types.
- [ ] Complete-call accuracy requires exactly one supported available call,
  schema validity, exact preferred tool, and exact typed arguments. A correct
  supported tool with a string PID earns tool-choice credit only, not complete
  correctness or argument validity.
- [ ] Golden cases cover wrong tool, wrong PID/hostname, string and boolean
  PIDs, missing/extra arguments, unknown/unavailable tools, prose, no call,
  multiple calls, incomplete output, and trailing non-call prose.
- [ ] Counts and denominators include every record; unconditional argument
  exact-match can be true for a wrong tool but cannot imply complete-call match.
  Preserve separate tool-choice and schema-error diagnostics.
- [ ] Public-workflow tests and the actual native-template integration check
  run where dependencies/access permit; missing access is explicit, with no
  silent model-term acceptance or invented successful checks.

### Blocked by

- T1: Audit the frozen corpus and inspect leak-free model input.

## T3: Measure untouched-base validation through the shared runner

### What to build

Run the untouched pinned base model on all 75 validation incidents using the
shared native input, generation, parsing, and scoring path. Save real raw and
scored artifacts suitable for comparison with the future selected adapter.

### Acceptance criteria

- [ ] An isolated, pinned Windows-compatible runtime loads the original model
  on the available GPU after checking access and precision support; no default
  quantization, demonstrations, rule fallback, or investigation-tool execution.
- [ ] The same configurable runner supports base-only and base-plus-adapter
  loading without duplicating input, generation, parsing, or scoring logic.
- [ ] All 75 validation incidents receive one deterministic prediction attempt
  with declared generation limits and no evidence/declaration truncation.
- [ ] Per-record artifacts retain identities, prompt/catalog hashes, reference
  call outside the prompt, raw token IDs/text, parsed result, error status,
  match indicators, token counts, latency, and configuration identity.
- [ ] Aggregate output includes complete-call and tool-choice accuracy,
  unconditional argument exact-match, validity, per-tool counts, confusion
  matrix, and documented median/p95 latency measurement.
- [ ] Infrastructure failures retain the failed attempt and permit only a
  full affected-run restart under identical settings, never partial merging.
  Malformed model outputs are scored once without selective retries.
- [ ] Controlled public-workflow tests exercise interruptions and deterministic
  settings. Record actual validation results only if inference completes; if
  blocked, report the precise prerequisite and reproducible invocation.

### Blocked by

- T2: Produce a native FunctionGemma scored dry-run.

## T4: Demonstrate train-only LoRA learning and adapter reload

### What to build

Run a tiny training-data-only smoke test that follows the full path from
native supervised incidents through gradient updates to a saved, reloaded
adapter and generation through the shared runner.

### Acceptance criteria

- [ ] Use only two to five training incidents for a few gradient steps, with
  no validation/test optimization and no preview-derived training corpus.
- [ ] Verify native supervised target tokens and assistant-completion loss
  masking using the actual processor/tokenizer and trainer; test a correct
  mask if the selected template/trainer lacks native support.
- [ ] Demonstrate a forward pass with finite loss, backward pass, and expected
  trainable LoRA parameters. Retain smoke configuration and memory observations.
- [ ] Save a reloadable adapter bound to the original base revision, reload it
  into that same untouched base, and generate through the shared prediction path.
- [ ] Measure train/development input and target lengths and feasible memory
  settings without inspecting test performance or silently truncating examples.
- [ ] Keep artifacts ignored, preserve base/source bytes, and report actual
  smoke execution separately from unit tests and scientific outcomes.
- [ ] Missing model access, GPU libraries, or training compatibility yields an
  explicit blocker; no training success, adapter, or metric is fabricated.

### Blocked by

- T2: Produce a native FunctionGemma scored dry-run.

## T5: Verify paired reports and family-clustered uncertainty with fixtures

### What to build

Compare two controlled prediction runs through the public reporting workflow
and obtain exact paired outcomes, per-tool changes, and family-clustered
uncertainty. Fix the reporting rules before any final test predictions exist.

### Acceptance criteria

- [ ] Controlled fixture runs produce side-by-side metric numerators,
  denominators, percentages, absolute percentage-point differences, per-tool
  breakdowns, confusion matrices, and both-correct/both-wrong/corrected/regressed
  groups whose counts equal the evaluated record count.
- [ ] Missing/duplicate IDs, changed order, mismatched prompt/tool hashes, or
  incompatible run settings fail comparison instead of dropping records.
- [ ] Tool-choice, argument, and malformed/schema-call failures remain separate
  and follow the diagnostic distinctions from the scored workflow.
- [ ] Family-clustered resampling preserves both arms and all five records of
  each sampled family together. Declare the bootstrap procedure, seed,
  replicate count, and interval definition before final test scoring.
- [ ] Fixed fixture inputs and a fixed resampling seed yield reproducible
  report artifacts. No real frozen-test predictions or labels are used for
  report implementation or fixture tuning.
- [ ] Examples in fixture reports are labeled as controlled fixtures; eventual
  real corrected/regressed/persistent examples must come from actual predictions.
- [ ] Reports disclose the single-seed pilot, correlated families, synthetic
  policy-derived labels, prior author review of two test incidents, and lack
  of independent expert or real-world validation. No improvement is assumed.

### Blocked by

- T2: Produce a native FunctionGemma scored dry-run.

## T6: Train the bounded pilot and select a validation-best adapter

### What to build

Perform the declared single-seed LoRA pilot on all 350 training incidents,
evaluate complete epochs on validation through the same runner, and select
one reproducibly reloadable adapter using the agreed deterministic rule.

### Acceptance criteria

- [ ] Declare one training seed, at most three exact configurations, their fixed
  order, and training limits before full candidate training. Use prior resource
  measurements to set feasible values; never add trials because scores disappoint.
- [ ] Start only after baseline validation is complete and the train-only
  learning/save/reload smoke workflow succeeds.
- [ ] Optimize on all and only the 350 training incidents. Evaluate saved
  adapters on the same 75 validation incidents after each full training epoch.
- [ ] Select by highest validation complete-call accuracy, then fewer training
  steps, then fewer trainable parameters, then predeclared configuration order.
  Validation loss is diagnostic and test outcomes play no role.
- [ ] Public-workflow tests with controlled checkpoints verify the trial bound,
  every tie-breaker, and prohibition on test-based selection.
- [ ] Retain declared versions/revisions, seeds, LoRA settings, optimizer,
  scheduler, learning rate, batch/accumulation, epochs, precision, length limits,
  trainable parameter counts, losses, validation task scores, and GPU memory.
- [ ] Save and reload the selected adapter with its original base identity;
  retain selected tuned-validation predictions and comparison-ready metrics.
- [ ] Preserve source bytes and base weights; report completed and blocked
  stages honestly. A worse tuned model remains an acceptable pilot outcome.

### Blocked by

- T3: Measure untouched-base validation through the shared runner.
- T4: Demonstrate train-only LoRA learning and adapter reload.

## T7: Freeze the selected experiment and enforce test-run guards

### What to build

Freeze the selected adapter, data, runtime, inference, scoring, and reporting
identities, then demonstrate that the final-test workflow rejects changes and
handles infrastructure interruptions without consuming real test predictions.

### Acceptance criteria

- [ ] A protocol lock identifies source/membership/catalog hashes, base model
  revision, selected adapter checksum, formatter/parser/evaluator/reporting
  identities, software, generation settings, training seed, metrics, and
  predeclared family-clustered uncertainty settings.
- [ ] Both final-test arms and comparison require a valid lock. Mutating any
  relevant identity rejects the stale lock before a purported paired result.
- [ ] Controlled fixture tests exercise missing locks, changed data/config/code,
  changed adapter/base, unavailable inputs, mismatched arms, and interrupted
  runs without reading test narratives or using test scores for development.
- [ ] Only adapter application and necessary arm identity differ between the
  paired arms; require identical incident order, prompt and tool hashes, and
  relevant generation/scoring settings.
- [ ] Infrastructure-failure recovery preserves partial failed attempts and
  restarts the whole affected arm with identical settings. No resume, mixing
  attempts, or retrying malformed model responses. Settings changes require
  a new protocol and transparent disclosure of test exposure.
- [ ] Failed and completed attempts remain distinguishable; a completed run
  cannot be repeatedly rerun merely to seek better results.
- [ ] Lock creation and checks are verifiable before real final-test inference;
  the lock is not a claim that independent validation or inference has occurred.

### Blocked by

- T5: Verify paired reports and family-clustered uncertainty with fixtures.
- T6: Train the bounded pilot and select a validation-best adapter.

## T8: Run the final paired test and deliver the reproducible pilot report

### What to build

Execute the frozen original-base and selected-adapter comparison on the same
75 test incidents, then generate the already-verified report from their actual
predictions. Provide the complete measured result and its limitations without
using it to revise the model or protocol.

### Acceptance criteria

- [ ] Verify the protocol lock, run the original base and then that same base
  with the frozen adapter, and retain 75 complete records per arm in identical
  incident order with matching prompt/tool identities and run settings.
- [ ] Use one prediction per incident; separate model failures from run
  infrastructure failures and apply the confirmed full-run restart policy.
- [ ] The paired report includes real side-by-side counts, percentages,
  percentage-point changes, four outcome groups summing to 75, per-tool changes,
  confusion matrices, documented latency, and predeclared family-clustered
  uncertainty across the 15 frozen test families.
- [ ] Real corrected, regressed, and persistent-failure examples are drawn
  solely from retained predictions. Distinguish malformed-call, wrong-tool,
  and wrong-argument failures without claiming a causal learning explanation.
- [ ] Treat final results as report-only. Any later performance-driven change
  is a versioned different experiment with disclosed test reuse.
- [ ] Provide exact Windows-compatible reproduction commands, runtime and model
  identities, local artifact locations, actual existing/new check results, and
  clear distinctions among implemented, smoke-tested, and fully executed stages.
- [ ] Verify source hashes, frozen memberships, public preview, Git index,
  history, and remote remain intact; keep data, model weights, credentials, raw
  predictions, and results unpublished unless separately authorized.
- [ ] If execution is blocked or incomplete, deliver precise errors and next
  commands without fabricating metrics or calling partial output a final study.

### Blocked by

- T7: Freeze the selected experiment and enforce test-run guards.

## Breakdown review

Approved and published graph: T1 -> T2; T2 -> T3, T4, T5; T3 + T4 -> T6;
T5 + T6 -> T7; T7 -> T8. The uncertainty/reporting workflow is deliberately
ready before the protocol lock and final test. Baseline validation, LoRA smoke,
and fixture-based reporting have no unnecessary dependencies on one another.

The user approved the size, blocking edges, and publication of all eight
tickets. They were created in dependency order using native blocking edges.
The separate specification remains unpublished and no parent issue was created.
No implementation starts as a result of publication; a later user instruction
is still required. No Git staging, commit, or push was performed.
