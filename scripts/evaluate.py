"""Evaluate stored predictions and redraw every figure."""

import logging
import sys

from nids import evaluation, figures

LOGGER = logging.getLogger(__name__)


def main() -> int:
    """Score every stored run and refresh the figures."""
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    records = evaluation.evaluate_all()
    figures.draw_all(records)
    LOGGER.info('evaluated %s runs', len(records))
    return 0


if __name__ == '__main__':
    sys.exit(main())
