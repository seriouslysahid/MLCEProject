"""Write results/splits.json for the corrected dataset."""

import argparse
import logging
import sys

from nids import dataset, split_builder
from nids.config import DATA_DIR

LOGGER = logging.getLogger(__name__)


def main() -> int:
    """Load the dataset and describe the four splits."""
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    options = _parse()
    frame = dataset.clean_frame(dataset.load_raw(options.directory))
    split_builder.write_report(split_builder.build_report(frame))
    LOGGER.info('splits written for %s rows', frame.shape[0])
    return 0


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='build_splits')
    fallback = str(DATA_DIR / 'cicids2017')
    parser.add_argument('directory', nargs='?', default=fallback)
    return parser.parse_args()


if __name__ == '__main__':
    sys.exit(main())
