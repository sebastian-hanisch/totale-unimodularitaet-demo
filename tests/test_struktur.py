"""Blockformen, Reihenfolgesuche und das Verfahren aus dem Beweis."""

import numpy as np
import pytest

import tum_core as C
import tum_instances as I
import tum_rng
import tum_struktur as S

H6 = I.sets_matrix(4, [{1}, {3, 0}, {1, 2, 3}, {0, 1, 2}])


def test_block_predicates():
    assert S.is_cyclic_block([1, 0, 0, 1]) and not S.is_linear_block([1, 0, 0, 1])
    assert S.is_linear_block([0, 1, 1, 0]) and S.is_cyclic_block([0, 0, 0]) and S.is_linear_block([1, 1, 1])
    assert not S.is_cyclic_block([1, 0, 1, 0])
    assert S.block_start([1, 0, 0, 1]) == 3 and S.block_start([1, 1, 1]) == 0


def test_check_order_validator():
    M = np.array([[1, 0, 1], [0, 1, 1]])
    assert S.check_order(M, [0, 2, 1], False)
    assert not S.check_order(M, [0, 1, 2], False)
    assert S.check_order(M, [0, 1, 2], True)


def test_split_on_seven_periods_has_row_and_column_form():
    M = I.matrix_for("geteilt", 7, 2)
    assert not all(S.is_cyclic_block(M[:, j]) for j in range(7))       # so nummeriert ist es kein Block
    col, done = S.column_order(M)
    assert done and col is not None and S.check_order(M.T, col, True)
    assert S.row_order(M)[0] is not None


@pytest.mark.parametrize("family,t", [("k4", 6), ("k4eins", 6), ("geteilt", 8), ("geteilt", 12)])
def test_split_patterns_without_any_order(family, t):
    M = I.matrix_for(family, t, 2)
    assert S.row_order(M) == (None, True)
    assert S.column_order(M) == (None, True)


def test_nested_blocks_have_column_form_but_no_row_form():
    assert S.column_order(H6)[0] is not None
    assert S.row_order(H6) == (None, True)
    assert S.has_nested(H6)
    assert not S.has_nested(I.matrix_for("gleich", 7, 5))


def test_equal_length_blocks_have_both_forms():
    M = I.matrix_for("gleich", 9, 4)
    assert S.row_order(M)[0] is not None and S.column_order(M)[0] is not None


def test_identical_columns_are_placed_together():
    M = I.sets_matrix(3, [{0}, {1, 2}, {0}, {1}])
    order, done = S.row_order(M, cyclic=False)
    assert done and sorted(order) == [0, 1, 2, 3]
    pos = [order.index(0), order.index(2)]
    assert abs(pos[0] - pos[1]) == 1


def test_budget_gives_undetermined():
    M = I.matrix_for("k4", 6, 2)
    assert S.row_order(M, budget=1) == (None, False)


def test_signed_matrices_are_rejected():
    with pytest.raises(ValueError):
        S.row_order(np.array([[1, -1]]))


def test_relabel_split_to_blocks_of_four():
    M = I.matrix_for("geteilt", 7, 2)
    N = S.relabel_rows(M, S.multiplier_relabel(7, 2))
    assert all(S.is_cyclic_block(N[:, j]) and N[:, j].sum() == 4 for j in range(7))
    assert sorted(N.T.tolist()) == sorted(I.matrix_for("gleich", 7, 4).T.tolist())


def test_relabel_alternating_to_blocks_of_three():
    M = I.pattern_matrix(7, [(1, 0, 1, 0, 1)])[0]
    N = S.relabel_rows(M, S.multiplier_relabel(7, 3))
    assert sorted(N.T.tolist()) == sorted(I.matrix_for("gleich", 7, 3).T.tolist())


def test_multiplier_must_be_coprime():
    with pytest.raises(ValueError):
        S.multiplier_relabel(8, 2)


def test_merge_equal_columns_adds_upper_bounds():
    M = I.sets_matrix(2, [{0}, {1}, {0}])
    A, groups, bounds = S.merge_equal_columns(M, [2, None, 3])
    assert A.shape == (2, 2) and groups == [[0, 2], [1]] and bounds == [5, None]


def test_prefer_long_moves_weight_to_the_longer_shift():
    # Schicht {0} liegt in Schicht {0, 1}; bei Summe 1 und Bedarf (1, 0) bevorzugt das Zweitziel die lange
    A = I.sets_matrix(2, [{0}, {0, 1}])
    x = S.prefer_long(A, [1, 0], 1.0, [None, None])
    assert x == pytest.approx([0, 1])


def test_proof_on_nested_blocks():
    steps = S.solve_by_proof(H6, np.ones(4, dtype=int), [0, 1, 2, 3])
    assert not steps.nested_fraction and steps.row_form and steps.rest_integral
    assert int(steps.solution.sum()) == 2 and C.check_cover(H6, np.ones(4), steps.solution)


def test_proof_respects_upper_bounds_and_infeasibility():
    M = I.matrix_for("gleich", 5, 3)
    steps = S.solve_by_proof(M, np.ones(5, dtype=int), list(range(5)), upper=[1] * 5)
    assert int(steps.solution.sum()) == 2 and steps.solution.max() <= 1
    assert S.solve_by_proof(M, np.full(5, 4), list(range(5)), upper=[1] * 5) is None


def test_proof_needs_a_block_order():
    with pytest.raises(ValueError):
        S.solve_by_proof(I.matrix_for("geteilt", 8, 2), np.ones(8, dtype=int), list(range(8)))


def test_proof_after_relabeling_the_split_pattern():
    M = I.matrix_for("geteilt", 7, 2)
    order, _ = S.column_order(M)
    for seed in range(30):
        b = I.draw_demand(tum_rng.SplitMix64(seed), 7)
        steps = S.solve_by_proof(M, b, list(order))
        assert int(steps.solution.sum()) == C.solve_ip(M, np.ones(7), b).value
        assert C.check_cover(M, b, steps.solution)


def test_one_sum_shortcut_returns_a_flag():
    M = I.matrix_for("gleich", 5, 3)
    assert S.one_sum_shortcut(M, np.ones(5), [1 / 3] * 5) is True      # Zeilenform: bei Summe 2 jede Ecke ganzzahlig
