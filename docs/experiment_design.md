# Experiment design interview

Status: design interview concluded; user explicitly chose design-only work.
No experiment implementation or training has started. Implementation requires
a later user instruction. Decisions below originate from the updated user
brief and confirmed interview answers.

## Settled constraints

- Extend the existing huntLoRA repository.
- Consume the existing 500 incidents and their 350/75/75 assignments unchanged.
- Use the unchanged public tool catalog for both experimental arms.
- Compare the original FunctionGemma 270M model with the same model plus a LoRA
  adapter, using one shared inference and scoring path.
- Learn only from the 350 training incidents; validation supports development
  and selection. Freeze the protocol and selected adapter before final test
  inference. Never execute the investigation functions.
- Complete-call accuracy is the primary outcome; negative results are valid.
- Keep the full local dataset, model artifacts, and results out of Git.
- Preserve existing Git state; do not commit or push this work.
- Keep inferred implementation choices separate from decisions confirmed in
  the interview. Resolve terminology in the root GLOSSARY.md.

## Verified environment facts

- The initial commit c7cb68c is already committed and pushed. The brief's
  description of ten staged, uncommitted files is stale.
- The existing split files are accessible with 350/75/75 nonempty records.
- examples/tools.json and the local dataset's configs/tools.json are
  byte-identical.
- The Windows host reports an RTX 4070 Ti SUPER with approximately 16 GB VRAM.
- Python 3.11 and 3.12 are available, but the default python is 2.7. The inspected
  Python environments do not contain the proposed ML dependency stack.

## Test-set exposure disclosure

Prior dataset-author review included two incidents in the frozen test split:
INC-249 (FAM-038) and INC-264 (FAM-046), through the existing 25-case pilot.
The five public preview records contain no test incidents. Preserve the frozen
split as required, disclose prior author review, and distinguish final
performance isolation from a claim that no contributor has ever seen a test
case. Do not inspect test narratives or labels for model development now.

## Confirmed interview decisions

1. The first study is a bounded exploratory pilot: one training seed and at
   most three predefined LoRA configurations. Select the adapter using the
   validation split. Do not expand the configuration search because results
   disappoint. Report family-clustered uncertainty; do not claim repeatability
   across seeds from this run.
2. Diagnostic tool-selection accuracy credits a complete, unambiguous single
   call naming the correct supported tool even when its arguments fail schema
   validation. Argument exact-match, schema validity, and complete-call match
   remain separate. For example, a string PID instead of the expected integer
   earns tool-choice credit only. Do not coerce or repair arguments. Unparseable,
   incomplete, unknown-tool, or multiple-call outputs earn no tool-choice credit.
3. Evaluate saved adapters after each full training epoch. Select the highest
   validation complete-call accuracy across the declared configurations. Break
   ties by fewer training steps, then fewer trainable parameters, then fixed
   configuration order. Declare that order before training.
4. Infrastructure failures stop the affected inference run. Preserve its
   partial artifacts as a failed attempt, and restart the entire affected run
   under identical settings; do not resume or combine partial predictions.
   Do not selectively retry malformed model responses. If settings must change
   to resolve a failure, invalidate the affected comparison and revise the
   protocol rather than present the changed run as the same locked experiment.

## Execution boundary

The user selected: "Keep this as design work; do not implement yet."
Do not implement the pipeline, install dependencies, download models, or run
training or inference. Preserve the existing dataset and Git state. No commit
or push is authorized by this design session. A later explicit implementation
request can reopen execution; the choices above remain the agreed design
unless the user revises them.

## Engineering choices to verify during implementation

Discover compatible package versions and the immutable model revision from
primary documentation and the actual runtime. Measure prompt/target lengths
and smoke-test memory before fixing feasible batch and sequence limits.
Record at most three exact candidate configurations before full training;
do not use validation or test performance to add further candidates. Preserve
original dataset bytes and public examples. Use isolated local dependencies,
and keep credentials, weights, derived data, and results ignored. Model access
or license barriers are reported rather than bypassed or silently accepted.

Software/native-format compatibility remains an engineering fact to verify
during a later authorized implementation, rather than an unresolved user
preference. Numeric hyperparameters and version pins have not been measured or
finalized. No proposed implementation detail has been accepted merely by being
written.
