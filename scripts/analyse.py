"""Write the delta analysis and refresh its chart."""

import sys

from nids import analysis


def main() -> int:
    """Rebuild results/analysis.json from stored metrics."""
    analysis.report()
    return 0


if __name__ == '__main__':
    sys.exit(main())
