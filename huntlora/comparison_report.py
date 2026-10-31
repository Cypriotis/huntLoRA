"""Human-readable view of measured paired artifacts; no invented examples."""
import json

from .metrics import METRICS, RATE_NAMES

LABELS = ('Tool choice', 'Unconditional arguments', 'Call validity', 'Complete-call (primary)')


def error_flags(row: dict) -> dict:
    """Independent flags may overlap; they are not paired outcome categories."""
    call_error = row['call_error']
    return dict(wrong_tool=row['call'] is not None and row['call']['tool'] != row['expected_tool_call']['tool'],
                wrong_arguments=row['call'] is not None and not row['argument_exact_match'],
                invalid_function_call=not row['schema_valid'], schema_violation=call_error == 'schema_invalid',
                malformed=row['parse_error'] is not None, missing_call=row['parse_error'] == 'no_call',
                multiple_calls=row['parse_error'] == 'multiple_calls', unsupported_tool=call_error == 'unknown_tool',
                unavailable_tool=call_error == 'unavailable_tool', output_truncation=row['error'] == 'generation_truncated')


def render_comparison(result: dict, paired: list[dict], uncertainty: dict) -> str:
    fixture = result['comparability_checks']['source_kind'] == 'controlled_fixture'
    lines = ['# Paired comparison', '',
             'Controlled fixture results — not measured model performance.' if fixture else 'Measured paired model predictions.', '',
             f'Baseline: `{result["baseline_run_id"]}`; fine-tuned: `{result["finetuned_run_id"]}`.',
             f'Split: {result["dataset_split"]}; incidents: {result["total_incidents"]}.', '',
             '## Experiment configuration and provenance', '',
             'Both arms use identical recorded inputs, canonical tools, tokenizer, parsing and decoding. '
             'Comparability checks passed; metrics were recomputed from raw outputs. No incident was excluded.', '',
             'Source manifests and artifact checksums are retained in comparison.json. '
             + result['comparability_checks']['limitation'], '',
             '```json', json.dumps(result['run_configuration'], indent=2), '```', '',
             '## Accuracy', '', '| Metric | Baseline | Fine-tuned | Change (pp) |', '|---|---:|---:|---:|']
    for key, rate, label in zip(METRICS, RATE_NAMES, LABELS):
        cells = [f'{result[arm]["counts"][key]}/{result[arm]["denominator"]} '
                 f'({result[arm]["percentages"][rate]:.2f}%)' for arm in ('baseline', 'finetuned')]
        lines.append(f'| {label} | {cells[0]} | {cells[1]} | {result["differences_pp"][rate]:+.2f} |')
    lines += ['', 'Arguments use all incidents as denominator; schema-invalid calls can earn diagnostic tool-choice credit.',
              '', '## Paired outcomes', '']
    for category, count in result['paired_counts'].items():
        lines.append(f'- {category}: {count}; IDs: {", ".join(result["paired_incident_ids"][category]) or "none"}.')
    lines += ['', f'Net improvement: {result["net_improvement"]} incidents. '
              f'100 × (corrected − regressed) / N = {result["differences_pp"]["complete_call_accuracy"]:+.2f} pp.', '',
              '## Per preferred tool', '', '| Tool | Metric | Baseline | Fine-tuned | Change (pp) |', '|---|---|---:|---:|---:|']
    for tool, base in result['baseline']['per_tool'].items():
        tuned = result['finetuned']['per_tool'][tool]
        for key, rate, label in zip(METRICS, RATE_NAMES, LABELS):
            values = [f'{g["counts"][key]}/{g["denominator"]} '
                      + (f'({g["percentages"][rate]:.2f}%)' if g['denominator'] else '(n/a)') for g in (base, tuned)]
            change = result['per_tool_differences_pp'][tool][rate]
            lines.append(f'| {tool} | {label} | {values[0]} | {values[1]} | '
                         + (f'{change:+.2f}' if change is not None else 'n/a') + ' |')
    lines += ['', 'Tool-selection confusion matrices (rows: expected; columns: predicted) follow. '
              'Unparseable calls remain in the <invalid> column.', '', '```json',
              json.dumps({arm: result[arm]['confusion_matrix'] for arm in ('baseline', 'finetuned')}, indent=2), '```', '',
              '## Statistical uncertainty', '',
              f'Exact two-sided McNemar: corrected={uncertainty["mcnemar"]["corrected"]}, '
              f'regressed={uncertainty["mcnemar"]["regressed"]}, p={uncertainty["mcnemar"]["p_value"]:.8g}. '
              'Exploratory evidence; this incident-level test is not family-adjusted.',
              f'95% paired complete-call difference interval (pp): {uncertainty["confidence_interval_pp"]}.',
              f'Estimation: {uncertainty["estimator"]}; seed={uncertainty["seed"]}; '
              f'replicates={uncertainty["replicates"]}; families={uncertainty["family_count"]}.',
              uncertainty['family_clustering_policy'] + '. ' + uncertainty['quantile_definition'] + '.', '',
              '## Latency', '', result['latency']['interpretation'], '', '```json',
              json.dumps(result['latency'], indent=2), '```', '', '## Error analysis', '',
              'Error flags overlap; paired outcome groups are mutually exclusive.', '', '```json',
              json.dumps(result['error_flags'], indent=2), '```', '', '### Actual recorded examples', '']
    predicates = {
        'Corrected tool choice': lambda p: p['category'] == 'corrected' and error_flags(p['baseline'])['wrong_tool'],
        'Corrected arguments': lambda p: p['category'] == 'corrected' and p['baseline']['tool_choice_match']
                               and error_flags(p['baseline'])['wrong_arguments'],
        'Regression': lambda p: p['category'] == 'regressed',
        'Both wrong': lambda p: p['category'] == 'both_wrong',
    }
    for flag in result['error_flags']['baseline']:
        def has_flag(p: dict, selected: str = flag) -> bool:
            return any(error_flags(p[arm])[selected] for arm in ('baseline', 'finetuned'))
        predicates[f'Failure flag {flag}'] = has_flag
    for label, predicate in predicates.items():
        example = next((p for p in paired if predicate(p)), None)
        if example is None:
            lines += [f'{label}: No examples observed.', '']
            continue
        lines += [f'{label}: {example["incident_id"]}' + (' (controlled fixture).' if fixture else '.'), '',
                  '```json', json.dumps(dict(expected=example['expected_tool_call'],
                      **{arm: {key: example[arm][key] for key in ('raw_text', 'call', 'error')}
                         for arm in ('baseline', 'finetuned')}), indent=2), '```', '']
    change = result['differences_pp']['complete_call_accuracy']
    observed = 'higher' if change > 0 else 'lower' if change < 0 else 'equal'
    lines += ['## Threats to validity', '', *['- ' + note for note in uncertainty['assumptions_and_limitations']], '',
              '## Conclusion', '', f'The fine-tuned arm has {observed} observed complete-call accuracy '
              f'({change:+.2f} pp; net {result["net_improvement"]:+d} incidents). '
              'This is an observed practical effect with the uncertainty reported above. '
              'Corrections can reflect syntax or argument generation; they do not establish improved investigative reasoning. '
              'Neither significance nor a positive effect establishes real-world generalization.'
              + (' These controlled fixture results support workflow verification only.' if fixture else ''), '']
    return '\n'.join(lines)
