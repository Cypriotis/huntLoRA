"""Append-only official attempt identities, separate from the immutable protocol lock."""
from datetime import datetime, timezone
from pathlib import Path

from .pilot import file_checksum, read_json


def _save(path: Path, value: dict) -> None:
    from .freeze import serialize_manifest
    with path.open('xb') as saved:
        saved.write(serialize_manifest(value))


def begin_attempt(freeze_manifest: str | Path, arm: str, output: str | Path,
                  configuration_id: str, *, restart_from: str | Path | None = None) -> Path:
    """Reserve once; an explicit restart supersedes an incomplete whole attempt."""
    from .freeze import verify_freeze
    freeze_manifest, output = Path(freeze_manifest).resolve(), Path(output).resolve()
    if verify_freeze(freeze_manifest)['status'] != 'READY':
        raise ValueError('official attempt requires a valid freeze')
    if arm not in ('base', 'adapter'):
        raise ValueError('official attempt requires base or adapter arm')
    root = freeze_manifest.parent.parent / 'test_attempts' / freeze_manifest.parent.name / arm
    root.mkdir(parents=True, exist_ok=True)
    claim = root / '.claim'
    claim.mkdir(exist_ok=False)
    try:
        previous = sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdecimal())
        prior = None
        if previous:
            last = previous[-1]
            prior = read_json(last / 'attempt.json')
            outcome = read_json(last / 'outcome.json') if (last / 'outcome.json').exists() else {'status': 'running'}
            if outcome['status'] == 'completed':
                raise ValueError('completed official arm cannot be rerun or replaced')
            if (restart_from is None or Path(restart_from).resolve() != Path(prior['output'])
                    or configuration_id != prior['configuration_id']
                    or file_checksum(freeze_manifest) != prior['freeze_sha256']):
                raise ValueError('restart requires latest incomplete attempt with identical frozen configuration')
            if outcome['status'] == 'running':
                _save(last / 'outcome.json', dict(status='interrupted', superseded_by=str(output),
                                                  recorded_at_utc=datetime.now(timezone.utc).isoformat()))
        elif restart_from is not None:
            raise ValueError('restart has no recorded official predecessor')
        if output.exists() or any(read_json(p / 'attempt.json')['output'] == str(output) for p in previous):
            raise FileExistsError('official output already exists or was reserved')
        attempt = root / f'{len(previous) + 1:06d}'
        attempt.mkdir(exist_ok=False)
        _save(attempt / 'attempt.json', dict(arm=arm, output=str(output), configuration_id=configuration_id,
            freeze_manifest=str(freeze_manifest), freeze_sha256=file_checksum(freeze_manifest),
            restart_of=prior['output'] if prior else None, started_at_utc=datetime.now(timezone.utc).isoformat()))
        return attempt
    finally:
        claim.rmdir()


def finish_attempt(attempt: str | Path, status: str) -> None:
    if status not in ('failed', 'completed'):
        raise ValueError('attempt outcome must be failed or completed')
    attempt = Path(attempt)
    claim = attempt.parent / '.claim'
    claim.mkdir(exist_ok=False)
    try:
        _save(attempt / 'outcome.json', dict(status=status, recorded_at_utc=datetime.now(timezone.utc).isoformat()))
    finally:
        claim.rmdir()


def verify_official_attempt(attempt: str | Path, output: str | Path) -> dict:
    attempt = Path(attempt)
    record = read_json(attempt / 'attempt.json')
    if (record['output'] != str(Path(output).resolve())
            or read_json(attempt / 'outcome.json')['status'] != 'completed'):
        raise ValueError('incomplete or unrelated attempt cannot be an official result')
    return record
