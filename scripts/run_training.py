"""Run the model grid and write results/runs."""

import argparse
import logging
import sys

from nids import dataset, runner
from nids.config import DATA_DIR, PREDICTIONS_DIR, RUNS_DIR
from nids.models import MODEL_NAMES

LOGGER = logging.getLogger(__name__)
DEFAULT_SEEDS = (42, 2, 123)
FOLD_SEEDS = (42,)


def main() -> int:
    """Prepare the data, train every requested model, keep the records."""
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    options = _parse()
    for directory in (RUNS_DIR, PREDICTIONS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    parts = dataset.prepare(options.directory)
    LOGGER.info('prepared %s rows', parts['rows'])
    records = runner.run_pairwise(
        parts,
        options.protocols,
        options.models,
        options.seeds,
        options.force,
    )
    records += runner.run_leave_out(
        parts,
        options.models,
        FOLD_SEEDS,
        options.force,
    )
    LOGGER.info('finished %s runs', len(records))
    return 0


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='run_training')
    _add_arguments(parser)
    return parser.parse_args()


def _add_arguments(parser) -> None:
    fallback = str(DATA_DIR / 'cicids2017')
    parser.add_argument('directory', nargs='?', default=fallback)
    parser.add_argument('--protocols', nargs='+', default=['E1', 'E2', 'E3'])
    parser.add_argument('--models', nargs='+', default=list(MODEL_NAMES))
    parser.add_argument(
        '--seeds',
        nargs='+',
        type=int,
        default=list(DEFAULT_SEEDS),
    )
    parser.add_argument('--force', action='store_true')


if __name__ == '__main__':
    sys.exit(main())
