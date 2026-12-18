"""Correctness tests for the assignment solver.

The C++ kernel and the pure-Python fallback are checked against an independent
brute-force optimum, so a regression in either implementation is caught.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from prism import _C
from prism.models.loss import _hungarian_python, _solve_assignment


def brute_force_optimum(cost: np.ndarray) -> float:
    rows, cols = cost.shape
    best = float("inf")
    for permutation in itertools.permutations(range(cols), rows):
        best = min(best, sum(cost[i, permutation[i]] for i in range(rows)))
    return best


@pytest.mark.parametrize("size", [3, 4])
def test_square_matching_is_optimal(size):
    rng = np.random.default_rng(size)
    for _ in range(10):
        cost = rng.uniform(0, 10, size=(size, size))
        for solver in (_hungarian_python, _solve_assignment):
            matches = solver(cost)
            assert len(matches) == size
            assert len({row for row, _ in matches}) == size
            assert len({col for _, col in matches}) == size
            total = sum(cost[row, col] for row, col in matches)
            assert total == pytest.approx(brute_force_optimum(cost), abs=1e-9)


def test_rectangular_matching():
    cost = np.array([[4.0, 1.0], [3.0, 2.0], [5.0, 6.0]])
    matches = _solve_assignment(cost)
    assert len(matches) == 2
    assert sorted(cost[row, col] for row, col in matches) == [1.0, 3.0]


def test_native_and_python_agree():
    if _C is None:
        pytest.skip("native extension not built")
    rng = np.random.default_rng(123)
    for _ in range(10):
        cost = rng.uniform(0, 1, size=(8, 5))
        native = sorted((int(r), int(c)) for r, c, _ in _C.hungarian_match(cost))
        python = sorted(_hungarian_python(cost))
        assert native == python
