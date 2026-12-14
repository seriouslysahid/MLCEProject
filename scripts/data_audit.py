"""Audit the dataset directory and write results/audit.json."""

import argparse
import logging
import sys

from nids import audit, dataset
from nids.config import DATA_DIR

LOGGER = logging.getLogger(__name__)


def main() -> int:
    """Hash the inputs, audit them and write the report."""
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    options = _parse()
    frame = dataset.load_dataset(options.directory)
    audit.write_report(frame, options.directory)
    LOGGER.info('audited %s rows', frame.shape[0])
    return 0


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='data_audit')
    fallback = str(DATA_DIR / 'cicids2017')
    parser.add_argument('directory', nargs='?', default=fallback)
    return parser.parse_args()


if __name__ == '__main__':
    sys.exit(main())
