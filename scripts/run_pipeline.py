"""Run audit, splits and training in a single process."""

import argparse
import json
import logging
import sys
from pathlib import Path

from nids import audit, dataset, manifest, models, runner, split_builder
from nids.config import DATA_DIR, PREDICTIONS_DIR, RESULTS_DIR, RUNS_DIR

LOGGER = logging.getLogger(__name__)
SEEDS = (42,)


def main() -> int:
    """Load once, write every artefact, train the grid."""
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    options = _parse()
    for directory in (RUNS_DIR, PREDICTIONS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    frame = dataset.load_dataset(options.directory)
    _write_audit(frame, options.directory)
    parts = dataset.prepare_frame(frame)
    split_builder.write_report(split_builder.report_from_parts(parts))
    records = runner.run_pairwise(
        parts,
        options.protocols,
        options.models,
        SEEDS,
    )
    records += runner.run_leave_out(parts, models.FOLD_MODELS, SEEDS)
    LOGGER.info('finished %s runs', len(records))
    return 0


def _write_audit(frame, directory: str) -> None:
    candidates = Path(directory).glob('*.csv')
    paths = sorted(str(path) for path in candidates)
    report = audit.audit_flows(frame)
    report['files'] = manifest.hash_files(paths)
    payload = json.dumps(report, indent=2, sort_keys=True)
    target = RESULTS_DIR / 'audit.json'
    target.write_text('{0}\n'.format(payload), encoding='utf-8')


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='run_pipeline')
    fallback = str(DATA_DIR / 'cicids2017')
    parser.add_argument('directory', nargs='?', default=fallback)
    parser.add_argument('--protocols', nargs='+', default=['E1', 'E2', 'E3'])
    parser.add_argument('--models', nargs='+', default=list(models.MODEL_NAMES))
    return parser.parse_args()


if __name__ == '__main__':
    sys.exit(main())
