"""The port goldens and the expm fixture are JSONL records (ruling R3), holding the values the JSON held.

Each pin is the sha256 of the canonical value (sorted keys, compact) measured on the ``.json`` file this
``.jsonl`` replaced (2026-11-24): bit-identical floats or the hash moves. A deliberate regeneration of a
golden updates its pin in the same commit.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from tests.port_goldens import GOLDENS, load_golden

# The expm fixture is four cards by matrix size, each under the large-file ceiling.
_FIXTURES = {
    size: GOLDENS.parent / 'fixtures' / f'expm_scipy_{size}.jsonl' for size in ('n2_11', 'n12_16', 'n20_28', 'n32_33')
}

_PINS = {
    GOLDENS / 'interp.jsonl': '99836debc2451a72fe0daa2a822b81e4c2a23274204338c0f4e46fe961309026',
    GOLDENS / 'linear_complex.jsonl': 'e97b6197a88e43820de4081e62fece71993c58aa632a32ccecd7cc5f432f070c',
    GOLDENS / 'linear.jsonl': 'a6b1ae6dabeb5a97073687c9ff267c39581fec2869e15962348d3d2cb55108d6',
    GOLDENS / 'nnls.jsonl': '689b375758e6b60490d72185a36657119778ce222d39f1a14387fb75b6d239a1',
    GOLDENS / 'nonlinear.jsonl': '495c578ec6586447f2764040b9eee8e7d7ea7c06599842cedb96ed208743d7c0',
    _FIXTURES['n2_11']: 'a761f106c89d508a1b742d230b9b0ea3f9a8077e0ba0bba0459a1d411c28dff7',
    _FIXTURES['n12_16']: '9b64d96c6f351642f30f08d1b7d0f0d5c8bbc9735b7586fa99e4f0cd88f0d280',
    _FIXTURES['n20_28']: '0a1dd7af7a7e40fed841c5ebc2b549b9b34de6ab897f4720418d04f829905e48',
    _FIXTURES['n32_33']: '06d933db3fd90958666857a546fbe2077b43558530126baf5430a67267618c62',
}


def _canonical(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _value(path):
    if path in _FIXTURES.values():
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    return load_golden(path)


@pytest.mark.parametrize('path', sorted(_PINS), ids=lambda p: p.name)
def test_the_jsonl_holds_the_value_the_json_held(path):
    assert _canonical(_value(path)) == _PINS[path]


def test_no_json_golden_is_left_beside_them():
    assert not list(GOLDENS.glob('*.json'))
    assert not list(_FIXTURES['n2_11'].parent.glob('*.json'))


def test_a_golden_of_two_lines_is_refused_by_name(tmp_path):
    """Planted control: the one-record reader says no."""
    two = tmp_path / 'two.jsonl'
    two.write_text('{}\n{}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='ONE JSONL record'):
        load_golden(two)
