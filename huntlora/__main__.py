"""Read-only corpus audit and model-input inspection commands."""
import argparse
import json
from pathlib import Path
import sys

from .corpus import SPLITS, _read, audit_dataset, build_model_input


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--dataset', type=Path, default=Path('security-incident-dataset'))
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('audit', help='Verify the complete frozen corpus and print its audit')
    inspect = commands.add_parser('inspect', help='Audit first, then print only permitted model input')
    inspect.add_argument('--split', choices=SPLITS, required=True)
    inspect.add_argument('--incident-id', required=True)
    dry = commands.add_parser('dry-run', help='Run five training incidents through native formatting and scoring')
    dry.add_argument('--source', choices=('fixture', 'model'), required=True)
    dry.add_argument('--responses', type=Path)
    dry.add_argument('--output', type=Path, required=True)
    dry.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    dry.add_argument('--max-new-tokens', type=int, default=128)
    dry.add_argument('--max-input-tokens', type=int, default=4096)
    dry.add_argument('--local-files-only', action='store_true')
    validation = commands.add_parser('validate', help='Evaluate all 75 frozen validation incidents')
    validation.add_argument('--output', type=Path, required=True)
    validation.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    validation.add_argument('--max-new-tokens', type=int, default=128)
    validation.add_argument('--max-input-tokens', type=int, default=4096)
    validation.add_argument('--local-files-only', action='store_true')
    validation.add_argument('--adapter', type=Path)
    validation.add_argument('--restart-from', type=Path)
    comparison = commands.add_parser('compare', help='Compare completed saved runs offline; no inference')
    comparison.add_argument('--baseline', type=Path, required=True)
    comparison.add_argument('--finetuned', type=Path, required=True)
    comparison.add_argument('--records', type=Path, required=True, help='Exact frozen split JSONL used by both runs')
    comparison.add_argument('--families', type=Path, required=True, help='Frozen label-rationale JSONL with family membership')
    comparison.add_argument('--catalog', type=Path, default=Path('examples/tools.json'))
    comparison.add_argument('--output', type=Path, required=True)
    comparison.add_argument('--freeze-manifest', type=Path)
    comparison.add_argument('--experiment-id')
    args = parser.parse_args()
    try:
        if args.command == 'compare':
            from .comparison import compare_runs
            project = args.project_root.resolve()
            output = (project / args.output).resolve()
            if not output.is_relative_to(project / 'artifacts') or output == project / 'artifacts':
                raise ValueError('comparison output must be a fresh directory inside ignored artifacts/')
            result = compare_runs(project / args.baseline, project / args.finetuned,
                records_path=project / args.records, family_metadata_path=project / args.families,
                catalog_path=project / args.catalog, output_dir=output,
                freeze_manifest=project / args.freeze_manifest if args.freeze_manifest else None,
                experiment_id=args.experiment_id)
            print(json.dumps(result, indent=2))
            return 0
        if args.command == 'validate':
            from .experiment import validation_run
            result = validation_run(args.project_root, args.dataset, args.output, device=args.device,
                max_new_tokens=args.max_new_tokens, max_input_tokens=args.max_input_tokens,
                local_files_only=args.local_files_only, adapter_path=args.adapter, restart_from=args.restart_from)
            print(json.dumps(result, indent=2))
            return 0
        if args.command == 'dry-run':
            from .experiment import training_dry_run
            result = training_dry_run(args.project_root, args.dataset, args.output,
                source_kind=args.source, responses_file=args.responses, device=args.device,
                max_new_tokens=args.max_new_tokens, max_input_tokens=args.max_input_tokens,
                local_files_only=args.local_files_only)
            print(json.dumps(result, indent=2))
            return 0
        if args.command == 'inspect' and args.split == 'test':
            raise ValueError('held-out inspection is unavailable through the development CLI')
        report = audit_dataset(args.project_root, args.dataset)
        result = report
        if args.command == 'inspect':
            root = Path(report['dataset_root'])
            rows = _read(root / f'data/{args.split}.jsonl')
            matches = [r for r in rows if r['incident']['incident_id'] == args.incident_id]
            if not matches:
                raise ValueError(f'incident ID not found in requested split: {args.incident_id}')
            result = build_model_input(matches[0], _read(root / 'configs/tools.json'))
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f'Workflow error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
