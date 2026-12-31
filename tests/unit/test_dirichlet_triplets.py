"""The native ``apply_dirichlet_triplets_real`` / ``_complex`` exits -- Dirichlet pinning as pure COO algebra.

Pinning is a physics-free sparse matrix operation and carries its own unit tests at the numerical
layer -- including the dtype preservation property required by complex harmonic solves. Each exit
takes ``(rows, cols, values, rhs, group_values, group_indices, bias)`` and returns
``(rows, cols, values, rhs)`` with every group pinned.
"""

from __future__ import annotations

import numpy as np
import pytest
from numerics_lab._native import apply_dirichlet_triplets_complex, apply_dirichlet_triplets_real
from scipy.sparse import coo_matrix

_I = np.int64
_ONE = np.array([0], dtype=_I)


def _dense(row, col, val, n):
    return coo_matrix((val, (row, col)), shape=(n, n)).toarray()


def _ids(*groups):
    return [np.asarray(g, dtype=_I) for g in groups]


def test_pinned_row_becomes_the_identity_row_and_rhs_takes_the_value():
    row = np.array([0, 0, 1, 1, 2], dtype=_I)
    col = np.array([0, 1, 0, 1, 2], dtype=_I)
    val = np.array([2.0, -1.0, -1.0, 2.0, 3.0])

    r, c, v, rhs = apply_dirichlet_triplets_real(row, col, val, np.zeros(3), np.array([5.0]), _ids([1]), 0.0)

    dense = _dense(r, c, v, 3)
    assert np.array_equal(dense[1], [0.0, 1.0, 0.0]), 'pinned row is not the identity row'
    assert rhs[1] == 5.0
    # Unpinned rows are untouched -- the COLUMN of a pinned index is deliberately NOT eliminated
    # (this is row-pinning, not static condensation), so row 0 keeps its -1 coupling.
    assert np.array_equal(dense[0], [2.0, -1.0, 0.0])


def test_bias_is_added_to_every_prescribed_value():
    *_, rhs = apply_dirichlet_triplets_real(
        _ONE, _ONE, np.array([1.0]), np.zeros(3), np.array([2.0]), _ids([0, 2]), 0.5
    )
    assert rhs[0] == 2.5
    assert rhs[2] == 2.5


def test_a_complex_rhs_keeps_its_phase():
    """The time-harmonic path pins a complex phasor; a real-only implementation would truncate it."""
    zeros = np.zeros(2, dtype=complex)
    _r, _c, v, rhs = apply_dirichlet_triplets_complex(
        _ONE, _ONE, np.array([1.0 + 0.0j]), zeros, np.array([1.0 + 2.0j]), _ids([1]), (0.0, 0.0)
    )
    assert rhs[1] == 1.0 + 2.0j
    assert np.iscomplexobj(v), 'the appended unit diagonal demoted a complex value array to real'


def test_an_empty_index_group_is_a_no_op():
    r, c, v, rhs = apply_dirichlet_triplets_real(
        _ONE, _ONE, np.array([1.0]), np.array([7.0]), np.array([0.0]), _ids([]), 0.0
    )
    assert rhs[0] == 7.0
    assert (len(r), len(c), len(v)) == (1, 1, 1)


def test_duplicate_indices_pin_once():
    """A repeated index must not append two diagonal entries (they would SUM to 2.0 in COO assembly)."""
    r, c, v, _ = apply_dirichlet_triplets_real(
        _ONE, _ONE, np.array([9.0]), np.zeros(1), np.array([3.0]), _ids([0, 0, 0]), 0.0
    )
    assert _dense(r, c, v, 1)[0, 0] == 1.0


def test_an_index_pinned_once_across_groups_gets_one_unit_diagonal():
    """Two groups naming one index at one value pin it once (the native kernel's one-map sweep, B83)."""
    rc = np.array([0, 1], dtype=_I)
    r, c, v, _ = apply_dirichlet_triplets_real(
        rc, rc, np.array([4.0, 4.0]), np.zeros(2), np.zeros(2), _ids([0], [0]), 0.0
    )
    assert _dense(r, c, v, 2)[0, 0] == 1.0


def test_an_index_pinned_to_two_values_is_refused_by_name():
    """Before, the later group silently won and the row read 2 (two unit diagonals)."""
    rhs = np.full(2, 9.0)
    with pytest.raises(ValueError, match='index 1 is pinned to two different values'):
        apply_dirichlet_triplets_real(_ONE, _ONE, np.array([1.0]), rhs, np.array([1.0, 2.0]), _ids([1], [1]), 0.0)
    assert np.array_equal(rhs, [9.0, 9.0]), 'a refused pin wrote to the rhs'
