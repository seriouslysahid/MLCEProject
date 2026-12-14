"""Rewrite the generated tables inside README.md."""

import sys
from pathlib import Path

from nids import tables
from nids.config import PROJECT_ROOT


def main() -> int:
    """Regenerate the README result block from stored metrics."""
    tables.write_readme(PROJECT_ROOT / 'README.md')
    return 0


if __name__ == '__main__':
    sys.exit(main())
