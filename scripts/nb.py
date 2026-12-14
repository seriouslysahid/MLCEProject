"""Edit a notebook by cell, without rewriting the whole file."""

import sys

from nbtool.cli import main

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
