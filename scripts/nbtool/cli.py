"""Command line interface for cell addressed notebook editing."""

import argparse
import sys

from nbtool import commands, mutations

TARGET = 'target'
STORE = 'store'
FLAG = 'flag'
INT = 'int'
TARGET_HELP = 'cell index or stable cell id'
SOURCE_HELP = 'file with the new source, - reads stdin'
ANCHOR_HELP = 'anchor cell index, id, or end'

COMMANDS = (
    ('list', 'list every cell', ()),
    (
        'show',
        'print the source of one cell',
        ((TARGET, TARGET_HELP, STORE, None),),
    ),
    (
        'set',
        'replace the source of one cell',
        (
            (TARGET, TARGET_HELP, STORE, None),
            ('--file', SOURCE_HELP, STORE, '-'),
        ),
    ),
    (
        'insert',
        'insert a cell after an anchor',
        (
            ('--after', ANCHOR_HELP, STORE, 'end'),
            ('--markdown', 'insert a markdown cell', FLAG, False),
            ('--file', SOURCE_HELP, STORE, '-'),
        ),
    ),
    (
        'delete',
        'remove one cell',
        ((TARGET, TARGET_HELP, STORE, None),),
    ),
    (
        'move',
        'move a cell to a new position',
        (
            (TARGET, TARGET_HELP, STORE, None),
            ('--to', 'destination index', INT, None),
        ),
    ),
    ('clear', 'clear stored outputs', ()),
    ('validate', 'check schema and execution order', ()),
    (
        'run',
        'execute the notebook in place',
        (('--allow-errors', 'keep going after errors', FLAG, False),),
    ),
)


def main(arguments: list[str]) -> int:
    """Parse arguments and run one command."""
    parser = build_parser()
    options = parser.parse_args(arguments)
    message = _apply(options)
    if message:
        sys.stdout.write('{0}\n'.format(message))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser from the command table."""
    parser = argparse.ArgumentParser(prog='nb')
    parser.add_argument('notebook', help='path to the .ipynb file')
    actions = parser.add_subparsers(dest='action', required=True)
    for specification in COMMANDS:
        _add_command(actions, specification)
    return parser


def _add_command(actions, specification) -> None:
    name, summary, flags = specification
    command = actions.add_parser(name, help=summary)
    _add_arguments(command, flags)


def _add_arguments(command, flags) -> None:
    for flag, summary, kind, default in flags:
        if kind == FLAG:
            command.add_argument(flag, help=summary, action='store_true')
        elif kind == INT:
            command.add_argument(flag, help=summary, type=int, required=True)
        else:
            command.add_argument(flag, help=summary, default=default)


def _apply(options) -> str:
    actions = {
        'list': commands.list_cells,
        'show': commands.show_cell,
        'validate': commands.validate_cells,
        'set': mutations.set_source,
        'insert': mutations.insert_cell,
        'delete': mutations.delete_cell,
        'move': mutations.move_cell,
        'clear': mutations.clear_cells,
        'run': mutations.run_document,
    }
    return actions[options.action](options.notebook, options)
