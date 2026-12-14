"""SHA256 manifests for every input file."""

import hashlib
from pathlib import Path

CHUNK_SIZE = 1024 * 1024


def hash_file(path: Path) -> str:
    """Hash one file without loading it into memory."""
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        block = stream.read(CHUNK_SIZE)
        while block:
            digest.update(block)
            block = stream.read(CHUNK_SIZE)
    return digest.hexdigest()


def hash_files(paths: list[str]) -> dict[str, str]:
    """Hash several files and keep only their names."""
    return {
        Path(path).name: hash_file(Path(path))
        for path in paths
    }


def write_manifest(path: Path, hashes: dict[str, str]) -> None:
    """Write a stable, sorted manifest file."""
    lines = [
        _manifest_line(name, digest)
        for name, digest in sorted(hashes.items())
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def _manifest_line(name: str, digest: str) -> str:
    return '{0}  {1}'.format(digest, name)
