"""Training-only diagnostic entry point; never a validation/test baseline."""
import json
from pathlib import Path

from .corpus import _read
from .test_access import development_audit
from .dry_run import ControlledSource, run_dry_run
from .native import MODEL_ID, MODEL_REVISION, load_tokenizer
from .runtime import load_model_source, runtime_versions
from .dry_run import run_evaluation


def _record_preflight_failure(output: Path, error: BaseException, **details) -> None:
    """Leave existing failed/partial attempts intact when preflight cannot proceed."""
    if not output.exists():
        output.mkdir(parents=True)
        report = dict(status='blocked', stage='preflight', model_id=MODEL_ID, model_revision=MODEL_REVISION,
                      error_type=type(error).__name__, error=str(error), **details)
        (output / 'run.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


def training_dry_run(project_root: str | Path, dataset_path: str | Path, output_dir: str | Path,
                     *, source_kind: str, responses_file: str | Path | None = None,
                     device: str = 'cuda', max_new_tokens: int = 128, max_input_tokens: int = 4096,
                     local_files_only: bool = False) -> dict:
    """Select the lowest training incident ID per canonical tool and run once."""
    project = Path(project_root).resolve()
    output = (project / output_dir).resolve()
    if not output.is_relative_to(project / 'artifacts'):
        raise ValueError('dry-run output must be inside the ignored project artifacts/ directory')
    if output.exists():
        raise FileExistsError('output already exists; use a new attempt directory')
    try:
        if source_kind not in ('fixture', 'model'):
            raise ValueError('source must be explicitly fixture or model')
        if type(max_input_tokens) is not int or max_input_tokens < 1:
            raise ValueError('max_input_tokens must be positive')
        audit = development_audit(project, project / dataset_path)
        root = Path(audit.pop('dataset_root'))
        catalog = _read(root / 'configs/tools.json')
        rows = sorted(_read(root / 'data/train.jsonl'), key=lambda r: r['incident']['incident_id'])
        selected = [next(r for r in rows if r['expected_tool_call']['tool'] == entry['function']['name'])
                    for entry in catalog]
        responses = None
        if source_kind == 'fixture':
            if responses_file is None:
                raise ValueError('fixture source requires an explicit responses JSON file')
            responses = _read(project / responses_file)
            if not isinstance(responses, list) or len(responses) != len(selected) or not all(isinstance(r, str) for r in responses):
                raise ValueError('fixture responses must contain exactly five raw output strings')
        elif responses_file is not None:
            raise ValueError('real-model execution cannot accept fixture responses')
        tokenizer = load_tokenizer(project / '.cache/huggingface/hub', local_files_only=local_files_only)
        source = (ControlledSource(responses, tokenizer) if responses is not None else
                  load_model_source(tokenizer, project / '.cache/huggingface/hub', device=device,
                                    max_new_tokens=max_new_tokens, local_files_only=local_files_only))
        return run_dry_run(selected, catalog, tokenizer, source, output, max_input_tokens=max_input_tokens,
            provenance={'audit': audit, 'selection': 'lowest training incident ID per canonical tool',
                        'split': 'train', 'packages': runtime_versions()})
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        _record_preflight_failure(output, exc, source_kind=source_kind)
        raise


def validation_run(project_root: str | Path, dataset_path: str | Path, output_dir: str | Path,
                   *, device: str = 'cuda', max_new_tokens: int = 128, max_input_tokens: int = 4096,
                   local_files_only: bool = False, adapter_path: str | Path | None = None,
                   restart_from: str | Path | None = None) -> dict:
    """Evaluate the entire existing validation split under one declared configuration."""
    project = Path(project_root).resolve()
    output = (project / output_dir).resolve()
    if not output.is_relative_to(project / 'artifacts') or output == project / 'artifacts':
        raise ValueError('validation output must be a fresh directory inside ignored artifacts/')
    if output.exists():
        raise FileExistsError('output already exists; use a new attempt directory')
    try:
        if type(max_input_tokens) is not int or max_input_tokens < 1:
            raise ValueError('max_input_tokens must be positive')
        audit = development_audit(project, project / dataset_path)
        root = Path(audit.pop('dataset_root'))
        catalog = _read(root / 'configs/tools.json')
        records = _read(root / 'data/validation.jsonl')
        tokenizer = load_tokenizer(project / '.cache/huggingface/hub', local_files_only=local_files_only)
        source = load_model_source(tokenizer, project / '.cache/huggingface/hub', device=device,
            max_new_tokens=max_new_tokens, local_files_only=local_files_only,
            adapter_path=project / adapter_path if adapter_path is not None else None)
        return run_evaluation(records, catalog, tokenizer, source, output, max_input_tokens=max_input_tokens,
            restart_from=project / restart_from if restart_from is not None else None,
            provenance={'audit': audit, 'split': 'validation', 'selection': 'all 75 frozen validation incidents',
                        'ordering': 'ascending incident ID', 'packages': runtime_versions()})
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        _record_preflight_failure(output, exc, split='validation')
        raise
