"""Tests that published numbers match stored results."""

import pytest

from nids import analysis, tables
from nids.config import PROJECT_ROOT

README = PROJECT_ROOT / 'README.md'
RESULTS_DOC = PROJECT_ROOT / 'docs' / 'RESULTS.md'
SLIDES = PROJECT_ROOT / 'PRESENTATION.md'
ENCODING = 'utf-8'
TOLERANCE = 0.0006
SPLITS = ((1, 'E1'), (2, 'E2'), (3, 'E3'))
NAMES = (
    ('Dummy (stratified)', 'dummy'),
    ('Dummy', 'dummy'),
    ('Logistic regression', 'logistic'),
    ('Linear SVM (hinge)', 'sgd'),
    ('Linear SVM', 'sgd'),
    ('PCA (20) + logistic', 'pca_logistic'),
    ('PCA + logistic', 'pca_logistic'),
    ('Random Forest', 'forest'),
    ('Random forest', 'forest'),
)


def _table_after(text: str, heading: str) -> list[list[str]]:
    lines = text[text.index(heading):].splitlines()[1:]
    table = []
    for line in lines:
        if not line.startswith('|'):
            if table:
                break
            continue
        cells = [cell.strip() for cell in line.strip('|').split('|')]
        table.append(cells)
    return [row for row in table if not _is_rule(row)]


def _is_rule(row: list[str]) -> bool:
    return all(set(cell) <= set('-: ') for cell in row)


def _name(label: str) -> str:
    return dict(NAMES)[label]


def _stored(key: str) -> dict:
    return analysis.load_metrics()[key]['metrics']


def test_readme_and_results_tables_match_metrics() -> None:
    assert tables.render_readme() in README.read_text(encoding=ENCODING)
    text = RESULTS_DOC.read_text(encoding=ENCODING)
    for row in _table_after(text, '## 1.')[1:]:
        for column, protocol in SPLITS:
            key = '{0}_{1}_42'.format(protocol, _name(row[0]))
            assert float(row[column]) == pytest.approx(
                _stored(key)['f1'],
                abs=TOLERANCE,
            )


def test_results_family_and_delta_tables() -> None:
    text = RESULTS_DOC.read_text(encoding=ENCODING)
    for row in _table_after(text, '## 5.')[1:]:
        key = 'E4_{0}_logistic_42'.format(row[0])
        assert float(row[2]) == pytest.approx(
            _stored(key)['recall'],
            abs=TOLERANCE,
        )
    lookup = {
        (entry['model'], entry['protocol']): entry
        for entry in analysis.deltas(analysis.load_metrics())
    }
    for row in _table_after(text, '## 3.')[1:]:
        stored = lookup[(_name(row[0]), 'E3')]
        assert float(row[3]) == pytest.approx(
            stored['delta_f1'],
            abs=TOLERANCE,
        )


def test_presentation_matches_metrics() -> None:
    slides = SLIDES.read_text(encoding=ENCODING)
    for row in _table_after(slides, '## Slide 5')[1:]:
        for column, protocol in SPLITS:
            key = '{0}_{1}_42'.format(protocol, _name(row[0]))
            assert float(row[column]) == pytest.approx(
                _stored(key)['f1'],
                abs=TOLERANCE,
            )
    for row in _table_after(slides, '## Slide 9')[1:]:
        key = 'E4_{0}_logistic_42'.format(row[0])
        assert float(row[1]) == pytest.approx(
            _stored(key)['recall'],
            abs=TOLERANCE,
        )
