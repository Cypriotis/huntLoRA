# Data preview walkthrough

These five records are copied from the generated 500-incident dataset.
They share a document-activity context but have different immediate information
gaps. Each tool appears once. This is a curated illustration, not an evaluation set.

Read `incidents.jsonl` as JSON Lines: one complete JSON object per line.
`tools.json` supplies the corresponding function definitions and argument schemas.

The expected call is a label. Exclude it and this walkthrough from inference prompts.
Use only the incident and tool definitions as model input.

## INC-188: get_process_tree

powershell.exe is under review on a finance Windows endpoint. A spreadsheet was opened immediately before an encoded PowerShell session appeared.

Relevant evidence:

- The session's command line and HTTPS destination are already recorded.
- Whether the live session descended from the spreadsheet or an unrelated management agent is unresolved.
- A spreadsheet was opened immediately before an encoded PowerShell session appeared.
- An analyst is triaging a local alert during a routine business session.
- The related workbook is budget-review.xlsm.
- The selected PID identifies a live powershell.exe instance at the observation time.

Expected call:

```json
{
  "arguments": {
    "process_id": 58392
  },
  "tool": "get_process_tree"
}
```

Immediate information gap: Whether the live session descended from the spreadsheet or an unrelated management agent is unresolved.

Why preferred: The missing execution relationship separates document-driven execution from coincidental administration.

Alternative boundaries:

- `get_network_connections`: Current socket endpoints do not supply the missing execution relationship between the identified live processes.
- `get_persistence_entries`: Current automatic-launch registrations do not supply the missing execution relationship between the identified live processes.
- `get_process_details`: Process metadata does not supply the missing execution relationship between the identified live processes.
- `get_windows_events`: The decision concerns a live execution branch; historical session evidence does not directly return that branch.

The required argument is copied directly from this incident. The preference
depends on the stated question and simulated tool scope; broader real-world
investigation could justify other actions.

## INC-335: get_process_details

powershell.exe is under review on a finance Windows endpoint. The document-to-PowerShell launch relationship is confirmed and no connection is currently observed.

Relevant evidence:

- The alert truncated the invocation.
- The omitted invocation parameters prevent distinguishing an inventory script from an encoded payload.
- The document-to-PowerShell launch relationship is confirmed and no connection is currently observed.
- An analyst is triaging a local alert during a routine business session.
- The related workbook is budget-review.xlsm.
- The selected PID identifies a live powershell.exe instance at the observation time.

Expected call:

```json
{
  "arguments": {
    "process_id": 58392
  },
  "tool": "get_process_details"
}
```

Immediate information gap: The omitted invocation parameters prevent distinguishing an inventory script from an encoded payload.

Why preferred: The target process command line directly supplies the missing execution parameters.

Alternative boundaries:

- `get_network_connections`: Current socket endpoints do not supply the missing runtime invocation or executable identity.
- `get_persistence_entries`: Current automatic-launch registrations do not supply the missing runtime invocation or executable identity.
- `get_process_tree`: Launch relationships do not supply the missing runtime invocation or executable identity.
- `get_windows_events`: Historical host events do not directly supply the current runtime invocation or executable identity.

The required argument is copied directly from this incident. The preference
depends on the stated question and simulated tool scope; broader real-world
investigation could justify other actions.

## INC-163: get_network_connections

powershell.exe is under review on a finance Windows endpoint. The spreadsheet-to-PowerShell chain and script invocation are known.

Relevant evidence:

- The script can optionally contact a remote helper.
- Whether the live PowerShell instance currently has an external peer is unknown.
- The spreadsheet-to-PowerShell chain and script invocation are known.
- An analyst is triaging a local alert during a routine business session.
- The related workbook is budget-review.xlsm.
- The selected PID identifies a live powershell.exe instance at the observation time.

Expected call:

```json
{
  "arguments": {
    "process_id": 58392
  },
  "tool": "get_network_connections"
}
```

Immediate information gap: Whether the live PowerShell instance currently has an external peer is unknown.

Why preferred: Process-bound connections resolve active external reachability without revisiting the known launch chain.

Alternative boundaries:

- `get_persistence_entries`: Current automatic-launch registrations do not supply the missing live association between the target process and its remote peers.
- `get_process_details`: Process metadata does not supply the missing live association between the target process and its remote peers.
- `get_process_tree`: Launch relationships do not supply the missing live association between the target process and its remote peers.
- `get_windows_events`: Historical host events do not directly supply the current live association between the target process and its remote peers.

The required argument is copied directly from this incident. The preference
depends on the stated question and simulated tool scope; broader real-world
investigation could justify other actions.

## INC-197: get_windows_events

powershell.exe is under review on a finance Windows endpoint. The document-launched PowerShell process and its arguments are recorded.

Relevant evidence:

- A user denies being signed in when it began.
- The account and logon session active on the endpoint at that time have not been established.
- The document-launched PowerShell process and its arguments are recorded.
- An analyst is triaging a local alert during a routine business session.
- The related workbook is budget-review.xlsm.
- The selected PID identifies a live powershell.exe instance at the observation time.

Expected call:

```json
{
  "arguments": {
    "hostname": "WIN-163"
  },
  "tool": "get_windows_events"
}
```

Immediate information gap: The account and logon session active on the endpoint at that time have not been established.

Why preferred: Host authentication records address actor/session chronology rather than repeating the known process evidence.

Alternative boundaries:

- `get_network_connections`: Current socket endpoints do not supply the missing audited host chronology and actor or outcome.
- `get_persistence_entries`: Current registrations do not establish the historical actor, time, or outcome identified in this case.
- `get_process_details`: Process metadata does not supply the missing audited host chronology and actor or outcome.
- `get_process_tree`: Launch relationships do not supply the missing audited host chronology and actor or outcome.

The required argument is copied directly from this incident. The preference
depends on the stated question and simulated tool scope; broader real-world
investigation could justify other actions.

## INC-394: get_persistence_entries

powershell.exe is under review on a finance Windows endpoint. A document-launched script and its invocation are known.

Relevant evidence:

- An alert reported a Run-key write attempt but not its result.
- Whether a matching automatic launch value is currently registered is unverified.
- A document-launched script and its invocation are known.
- An analyst is triaging a local alert during a routine business session.
- The related workbook is budget-review.xlsm.
- The selected PID identifies a live powershell.exe instance at the observation time.

Expected call:

```json
{
  "arguments": {
    "hostname": "WIN-163"
  },
  "tool": "get_persistence_entries"
}
```

Immediate information gap: Whether a matching automatic launch value is currently registered is unverified.

Why preferred: Current autorun inventory resolves registration state rather than inferring success from an attempted write.

Alternative boundaries:

- `get_network_connections`: Current socket endpoints do not supply the missing current automatic-launch configuration.
- `get_process_details`: Process metadata does not supply the missing current automatic-launch configuration.
- `get_process_tree`: Launch relationships do not supply the missing current automatic-launch configuration.
- `get_windows_events`: A past write or registration event does not prove the entry still exists or remains enabled.

The required argument is copied directly from this incident. The preference
depends on the stated question and simulated tool scope; broader real-world
investigation could justify other actions.

## Review status

All examples are synthetic, with policy-derived labels and author-reviewed
family reasoning. They have not received independent expert validation.
A successful schema check does not prove investigative correctness.
