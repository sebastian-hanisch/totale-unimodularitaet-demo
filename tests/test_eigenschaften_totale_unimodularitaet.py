"""Eigenschaften, die ohne bekannte Lösung gelten müssen (Drehen, Umsortieren, Transponieren, Zusatzschicht, Schranken)."""

import numpy as np
import pytest

import tum_core as C
import tum_instances as I
import tum_rng
import tum_struktur as S
import tum_tu as T


def instance(seed, t=7, m=8, max_cost=5):
    rng = tum_rng.SplitMix64(seed)
    M, c = I.random_blocks(rng, t, m, max_cost)
    return M, c, I.draw_demand(rng, t, 5), rng


def test_rotating_periods_with_the_demand_changes_nothing():
    for seed in range(30):
        M, c, b, rng = instance(seed)
        s = 1 + rng.below(6)
        M2, b2 = np.roll(M, s, axis=0), np.roll(b, s)
        assert C.solve_lp(M, c, b).value == pytest.approx(C.solve_lp(M2, c, b2).value)
        assert C.solve_ip(M, c, b).value == C.solve_ip(M2, c, b2).value
        assert (S.column_order(M)[0] is None) == (S.column_order(M2)[0] is None)


def test_permuting_shifts_keeps_values_and_the_tu_verdict():
    for seed in range(30):
        M, c, b, rng = instance(100 + seed, t=6, m=6)
        perm = list(range(6))
        rng.shuffle(perm)
        M2, c2 = M[:, perm], c[perm]
        assert C.solve_ip(M, c, b).value == C.solve_ip(M2, c2, b).value
        assert T.tu_test(M).status == T.tu_test(M2).status
        assert (S.row_order(M)[0] is None) == (S.row_order(M2)[0] is None)


def test_transposing_keeps_the_tu_verdict_and_swaps_row_and_column_form():
    for seed in range(40):
        M, _, _, _ = instance(200 + seed, t=5, m=6)
        assert T.tu_test(M).status == T.tu_test(M.T).status, seed
        assert (S.row_order(M)[0] is None) == (S.column_order(M.T)[0] is None)


def test_an_extra_shift_never_makes_it_more_expensive():
    for seed in range(30):
        M, c, b, rng = instance(300 + seed)
        extra = np.array([[rng.below(2)] for _ in range(7)])
        M2, c2 = np.hstack([M, extra]), np.append(c, 1 + rng.below(5))
        assert C.solve_ip(M2, c2, b).value <= C.solve_ip(M, c, b).value
        assert C.solve_lp(M2, c2, b).value <= C.solve_lp(M, c, b).value + 1e-9


def test_chain_of_bounds_with_unit_costs():
    """Kosten 1: aufgerundeter LP-Wert <= aufgerundete Summenschranke <= Optimum <= gestrichen <= blind."""
    for seed in range(60):
        M, _, b, _ = instance(400 + seed, t=8, m=10)
        c = np.ones(10, dtype=np.int64)
        r = C.compare_roundings(M, c, b)
        low = C.round_value(r.lp.value)
        bound = C.round_value(r.sum_rule.bound)
        assert low <= bound <= r.ip.value <= int(c @ r.pruned) <= int(c @ r.ceiled), seed


def test_sum_rule_bound_is_valid_with_unequal_costs():
    for seed in range(60):
        M, c, b, _ = instance(500 + seed)
        r = C.compare_roundings(M, c, b)
        assert r.lp.value - 1e-6 <= r.sum_rule.bound <= r.ip.value + 1e-6, seed
        if r.sum_rule.solution is not None:
            assert C.check_cover(M, b, r.sum_rule.solution) and int(c @ r.sum_rule.solution) == r.ip.value
        assert C.check_cover(M, b, r.ceiled) and C.check_cover(M, b, r.pruned)


def test_scaling_equal_costs_scales_the_value_rounding():
    for seed in range(20):
        M, _, b, _ = instance(600 + seed)
        one = C.compare_roundings(M, np.ones(8, dtype=np.int64), b)
        three = C.compare_roundings(M, np.full(8, 3), b)
        assert three.value_rounded == 3 * one.value_rounded and three.ip.value == 3 * one.ip.value


def test_relabeling_split_on_seven_keeps_the_optimum():
    M = I.matrix_for("geteilt", 7, 2)
    new = S.multiplier_relabel(7, 2)
    N = S.relabel_rows(M, new)
    for seed in range(40):
        b = I.draw_demand(tum_rng.SplitMix64(seed), 7)
        b2 = np.zeros_like(b)
        for p, q in enumerate(new):
            b2[q] = b[p]
        assert C.solve_ip(M, np.ones(7), b).value == C.solve_ip(N, np.ones(7), b2).value


def test_same_seed_same_instance():
    a = I.make_instance("zufall", 9, 2, 12, "zufall", "zufall", 77)
    b = I.make_instance("zufall", 9, 2, 12, "zufall", "zufall", 77)
    assert np.array_equal(a.M, b.M) and np.array_equal(a.c, b.c) and np.array_equal(a.b, b.b)
