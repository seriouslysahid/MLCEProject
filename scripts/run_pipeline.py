"""Run audit, splits, training and evaluation in a single process."""

import argparse
import logging
import sys

from nids import analysis, audit, dataset, evaluation, figures, models, runner
from nids import split_builder
from nids.config import DATA_DIR, PREDICTIONS_DIR, RUNS_DIR

LOGGER = logging.getLogger(__name__)
SEEDS = (42,)


def main() -> int:
    """Load once, write every artefact, train and evaluate the grid."""
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    options = _parse()
    for directory in (RUNS_DIR, PREDICTIONS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    raw = dataset.load_raw(options.directory)
    audit.write_report(raw, options.directory)
    parts = dataset.prepare_frame(dataset.clean_frame(raw))
    split_builder.write_report(split_builder.report_from_parts(parts))
    records = runner.run_pairwise(
        parts,
        options.protocols,
        options.models,
        SEEDS,
    )
    records += runner.run_leave_out(parts, models.FOLD_MODELS, SEEDS)
    figures.draw_all(evaluation.evaluate_all())
    analysis.report()
    LOGGER.info('finished %s runs', len(records))
    return 0


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='run_pipeline')
    fallback = str(DATA_DIR / 'cicids2017')
    parser.add_argument('directory', nargs='?', default=fallback)
    parser.add_argument('--protocols', nargs='+', default=['E1', 'E2', 'E3'])
    parser.add_argument('--models', nargs='+', default=list(models.MODEL_NAMES))
    return parser.parse_args()


if __name__ == '__main__':
    sys.exit(main())
