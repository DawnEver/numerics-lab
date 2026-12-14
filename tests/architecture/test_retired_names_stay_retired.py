"""Retired spellings stay retired: no shim, no alias, no prose that keeps the old name alive.

THE REGISTRY is the root ``retired.toml`` (the kit's D625 shape, layered on the family base): the one place an old
spelling may appear, each row with its successor, ruling, class and door. A rename is NOT backward compatible, so the
kit's bodies (``dev_lab.dev.famtests.retirednames``) scan the engine's Python and Rust sources and its tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
from dev_lab.dev import retired
from dev_lab.dev.famtests.retirednames import assert_no_retired_spelling, assert_rows_sound, hits

_ROOT: Final = Path(__file__).resolve().parents[2]
REGISTRY: Final = retired.load(_ROOT)
_EXEMPT: Final = (_ROOT / retired.LAB_FILE, Path(__file__))
_LAB_ROWS: Final = sorted(set(REGISTRY.rows) - set(retired.family().rows), key=lambda row: row.old)


def _sources() -> list[Path]:
    files = [*(_ROOT / 'python').rglob('*.py'), *(_ROOT / 'crates').rglob('*.rs'), *(_ROOT / 'tests').rglob('*.py')]
    exempt = {path.resolve() for path in _EXEMPT}
    return [path for path in files if path.resolve() not in exempt]


def _spelled(text: str) -> set[str]:
    return {row.old for row in hits(REGISTRY, text)}


def test_the_scan_sees_a_planted_retired_spelling() -> None:
    assert _spelled('use crate::linear::dirichlet::pin_rows;\nfine') == {'linear::dirichlet'}


def test_the_removed_trial_helper_is_seen_in_each_real_python_spelling() -> None:
    old = 'projection_fixed_point'
    for source in (
        f'from numerics_lab.time_integrators._trials import {old}',
        f'from ._trials import {old}',
        f'_trials.{old}(problem)',
        f'def {old}(problem): pass',
    ):
        assert _spelled(source) == {old}


def test_no_source_spells_a_retired_name() -> None:
    files = _sources()
    assert len(files) > 100, f'the scan reached only {len(files)} files'
    assert_no_retired_spelling(REGISTRY, files, exempt=_EXEMPT)


@pytest.mark.parametrize('row', _LAB_ROWS, ids=lambda row: f'{row.kind}:{row.spelled}')
def test_every_row_is_sound(row: retired.Row) -> None:
    live = '\n'.join(path.read_text(encoding='utf-8') for path in _sources())
    assert_rows_sound(row, live)
