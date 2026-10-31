"""Count every prediction; keep tool choice, arguments, and validity separate."""
import math
import statistics

METRICS = ('tool_choice_match', 'argument_exact_match', 'schema_valid', 'complete_call_match')
RATE_NAMES = ('tool_choice_accuracy', 'argument_exact_accuracy', 'schema_valid_rate', 'complete_call_accuracy')
OUTCOMES = ('correct', 'incorrect_tool', 'incorrect_arguments', 'malformed_call', 'unsupported_tool',
            'unavailable_tool', 'schema_violation', 'missing_call', 'multiple_calls', 'output_truncation')


def prediction_outcome(row: dict) -> str:
    """Choose one outcome; independent match/error flags remain on the record."""
    category = {'generation_truncated': 'output_truncation', 'unknown_tool': 'unsupported_tool',
                'unavailable_tool': 'unavailable_tool', 'schema_invalid': 'schema_violation',
                'no_call': 'missing_call', 'multiple_calls': 'multiple_calls',
                'incomplete_call': 'malformed_call', 'malformed_call': 'malformed_call',
                'non_call_prose': 'malformed_call'}.get(row['error'])
    if category:
        return category
    if not row['tool_choice_match']:
        return 'incorrect_tool'
    if not row['argument_exact_match']:
        return 'incorrect_arguments'
    return 'correct'


def aggregate_metrics(rows: list[dict], tools: list[str]) -> dict:
    if not rows or len({r['incident_id'] for r in rows}) != len(rows):
        raise ValueError('metrics require nonempty unique incident coverage')
    if any(r['expected_tool_call']['tool'] not in tools for r in rows):
        raise ValueError('unknown expected tool in prediction records')
    for row in rows:
        latency = row['latency_seconds']
        if latency is not None and (type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0):
            raise ValueError('invalid generation latency')
    counts = dict(records=len(rows), **{key: sum(int(row[key]) for row in rows) for key in METRICS})
    rates = {name: counts[key] / len(rows) for key, name in zip(METRICS, RATE_NAMES)}
    per_tool = {}
    matrix = {tool: {name: 0 for name in [*tools, '<invalid>']} for tool in tools}
    for tool in tools:
        group = [r for r in rows if r['expected_tool_call']['tool'] == tool]
        group_counts = dict(records=len(group), **{key: sum(int(r[key]) for r in group) for key in METRICS})
        group_rates = {name: group_counts[key] / len(group) if group else None
                       for key, name in zip(METRICS, RATE_NAMES)}
        per_tool[tool] = dict(denominator=len(group), counts=group_counts, rates=group_rates,
            percentages={name: value * 100 if value is not None else None for name, value in group_rates.items()})
    for row in rows:
        actual = row['call']['tool'] if row['call'] is not None else '<invalid>'
        if actual not in tools or row['error'] == 'unavailable_tool':
            actual = '<invalid>'
        matrix[row['expected_tool_call']['tool']][actual] += 1
    outcomes = {name: sum(prediction_outcome(row) == name for row in rows) for name in OUTCOMES}
    times = sorted(row['latency_seconds'] for row in rows if row['latency_seconds'] is not None)
    latency = dict(measured_records=len(times), median=statistics.median(times) if times else None,
                   p95=times[math.ceil(0.95 * len(times)) - 1] if times else None,
                   p95_method='nearest_rank_ceil_0.95_n')
    return dict(denominator=len(rows), counts=counts, rates=rates,
                percentages={name: value * 100 for name, value in rates.items()},
                per_tool=per_tool, confusion_matrix=matrix, outcome_counts=outcomes,
                outcome_percentages={name: value / len(rows) * 100 for name, value in outcomes.items()},
                latency_seconds=latency)


def render_metrics_report(metrics: dict, run: dict) -> str:
    lines = ['# Evaluation report', '', f'Status: {run["status"]}; source: {run["source_kind"]}.', '',
             f'Configuration: `{run["configuration_id"]}`.', '',
             '| Metric | Count / denominator | Percent |', '|---|---:|---:|']
    labels = ('Tool choice', 'Unconditional argument exact match', 'Schema validity', 'Complete-call')
    for key, name, label in zip(METRICS, RATE_NAMES, labels):
        lines.append(f'| {label} | {metrics["counts"][key]}/{metrics["denominator"]} | {metrics["percentages"][name]:.2f}% |')
    lines += ['', '## Per preferred tool', '', '| Tool | Records | Tool choice | Arguments | Validity | Complete-call |',
              '|---|---:|---:|---:|---:|---:|']
    for tool, group in metrics['per_tool'].items():
        entries = [f'{group["counts"][key]}/{group["denominator"]} '
                   + (f'({group["percentages"][name]:.2f}%)' if group['denominator'] else '(n/a)')
                   for key, name in zip(METRICS, RATE_NAMES)]
        lines.append('| ' + ' | '.join([tool, str(group['denominator']), *entries]) + ' |')
    lines += ['', 'Per-tool percentages and confusion matrix are retained in metrics.json.', '', '## Outcomes', '']
    lines += [f'- {name}: {count} ({metrics["outcome_percentages"][name]:.2f}%)'
              for name, count in metrics['outcome_counts'].items()]
    latency = metrics['latency_seconds']
    lines += ['', '## Latency', '', f'Median seconds: {latency["median"]}; p95 seconds: {latency["p95"]}.',
              'P95 uses nearest rank: sorted latencies at ceil(0.95 * n). Unmeasured fixture latency is null.',
              'Real timing synchronizes CUDA around generate; excludes loading, formatting, parsing and scoring. '
              'No warmup; first-call effects remain included.', '',
              'Every record remains in metric denominators. Outcomes are mutually exclusive; independent failure flags '
              'remain in predictions.jsonl. Synthetic policy-derived labels are not independent expert validation.', '']
    return '\n'.join(lines)
