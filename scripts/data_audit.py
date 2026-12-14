"""Audit the dataset directory and write results/audit.json."""

import argparse
import json
import logging
import sys
from pathlib import Path

from nids import audit, data, manifest
from nids.config import DATA_DIR, RESULTS_DIR

LOGGER = logging.getLogger(__name__)


def main() -> int:
    """Hash the inputs, audit them and write the report."""
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    options = _parse()
    report = _audit(options.directory)
    _write(report)
    LOGGER.info('audited %s rows', report['rows'])
    return 0


def _audit(directory: str) -> dict:
    paths = _paths(directory)
    hashes = manifest.hash_files(paths)
    manifest.write_manifest(DATA_DIR / 'MANIFEST.sha256', hashes)
    frame = data.read_flows(paths)
    report = audit.audit_flows(frame)
    report['files'] = hashes
    return report


def _write(report: dict) -> None:
    payload = json.dumps(report, indent=2, sort_keys=True)
    target = RESULTS_DIR / 'audit.json'
    target.write_text('{0}\n'.format(payload), encoding='utf-8')


def _paths(directory: str) -> list[str]:
    return sorted(str(path) for path in Path(directory).glob('*.csv'))


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='data_audit')
    fallback = str(DATA_DIR / 'cicids2017')
    parser.add_argument('directory', nargs='?', default=fallback)
    return parser.parse_args()


if __name__ == '__main__':
    sys.exit(main())
