"""Append-only official attempt identities, separate from the immutable protocol lock."""
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager
import os
import tempfile
import sys

from .pilot import file_checksum, read_json


def _save(path: Path, value: dict) -> None:
    from .freeze import serialize_manifest
    descriptor, temporary = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as saved:
            saved.write(serialize_manifest(value))
            saved.flush()
            os.fsync(saved.fileno())
        # Linking is atomic and refuses an existing outcome on both Windows and
        # POSIX. A crash leaves an ignorable pending file, never a partial record.
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def attempt_lock(root: Path):
    """OS-owned reservation released even when the process exits abruptly."""
    with (root / '.claim').open('a+b') as claim:
        claim.seek(0, 2)
        if claim.tell() == 0:
            claim.write(b'0')
            claim.flush()
        claim.seek(0)
        if sys.platform == 'win32':
            import msvcrt
            msvcrt.locking(claim.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(claim.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            claim.seek(0)
            if sys.platform == 'win32':
                msvcrt.locking(claim.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(claim.fileno(), fcntl.LOCK_UN)


def begin_attempt(freeze_manifest: str | Path, arm: str, output: str | Path,
                  configuration_id: str, *, restart_from: str | Path | None = None) -> Path:
    """Reserve once; an explicit restart supersedes an incomplete whole attempt."""
    from .freeze import verify_freeze, protocol_identity
    freeze_manifest, output = Path(freeze_manifest).resolve(), Path(output).resolve()
    if verify_freeze(freeze_manifest)['status'] != 'READY':
        raise ValueError('official attempt requires a valid freeze')
    if arm not in ('base', 'adapter'):
        raise ValueError('official attempt requires base or adapter arm')
    manifest = read_json(freeze_manifest)
    root = Path(manifest['project_root']) / 'artifacts/test_attempts' / protocol_identity(manifest) / arm
    root.mkdir(parents=True, exist_ok=True)
    with attempt_lock(root):
        reservations = sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdecimal())
        previous = [p for p in reservations if (p / 'attempt.json').exists()]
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
        elif restart_from is not None:
            raise ValueError('restart has no recorded official predecessor')
        if output.exists() or any(read_json(p / 'attempt.json')['output'] == str(output) for p in previous):
            raise FileExistsError('official output already exists or was reserved')
        if previous and outcome['status'] == 'running':
            _save(last / 'outcome.json', dict(status='interrupted', superseded_by=str(output),
                                              recorded_at_utc=datetime.now(timezone.utc).isoformat()))
        attempt = root / f'{len(reservations) + 1:06d}'
        attempt.mkdir(exist_ok=False)
        _save(attempt / 'attempt.json', dict(arm=arm, output=str(output), configuration_id=configuration_id,
            freeze_manifest=str(freeze_manifest), freeze_sha256=file_checksum(freeze_manifest),
            restart_of=prior['output'] if prior else None, started_at_utc=datetime.now(timezone.utc).isoformat()))
        return attempt


def finish_attempt(attempt: str | Path, status: str) -> None:
    if status not in ('failed', 'completed'):
        raise ValueError('attempt outcome must be failed or completed')
    attempt = Path(attempt)
    with attempt_lock(attempt.parent):
        _save(attempt / 'outcome.json', dict(status=status, recorded_at_utc=datetime.now(timezone.utc).isoformat()))


def verify_official_attempt(attempt: str | Path, output: str | Path) -> dict:
    attempt = Path(attempt)
    record = read_json(attempt / 'attempt.json')
    if (record['output'] != str(Path(output).resolve())
            or read_json(attempt / 'outcome.json')['status'] != 'completed'):
        raise ValueError('incomplete or unrelated attempt cannot be an official result')
    return record
