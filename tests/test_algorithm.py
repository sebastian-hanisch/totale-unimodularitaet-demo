"""Kern-Einheiten: Instanzen, LP, ganzzahlige Rechnung, die Rundungen. Erwartungswerte von Hand nachgerechnet."""

from fractions import Fraction as F

import numpy as np
import pytest

import tum_core as C
import tum_instances as I
import tum_rng


# ----------------------------------------------------------------------------------------------- Instanzen

def test_pattern_matrix_blocks_five_of_seven():
    M, info = I.pattern_matrix(7, [I.block(5)])
    assert M.shape == (7, 7)
    assert M.sum(0).tolist() == [5] * 7 and M.sum(1).tolist() == [5] * 7
    assert [int(p) for p in np.nonzero(M[:, 3])[0]] == [0, 3, 4, 5, 6]          # Schicht 3: 3,4,5,6,0
    assert info[3] == (0, 3)


def test_pattern_matrix_without_wrap_drops_wrapping_starts():
    M, info = I.pattern_matrix(7, [I.block(3), I.block(5)], cyclic=False)
    assert M.shape == (7, 8)                                                     # 5 Starts der Länge 3, 3 der Länge 5
    assert [s for p, s in info if p == 1] == [0, 1, 2]


def test_split_pattern_columns():
    M = I.matrix_for("geteilt", 7, 2)
    assert [int(p) for p in np.nonzero(M[:, 0])[0]] == [0, 1, 3, 4]


def test_demand_comes_from_splitmix_in_order():
    rng = tum_rng.SplitMix64(5)
    expected = [rng.next_u64() % 11 for _ in range(7)]
    inst = I.make_instance("gleich", 7, 5, 10, "eins", "zufall", 5)
    assert inst.b.tolist() == expected


def test_random_costs_are_drawn_before_the_demand():
    rng = tum_rng.SplitMix64(9)
    costs = [1 + rng.next_u64() % 9 for _ in range(7)]
    demand = [rng.next_u64() % 11 for _ in range(7)]
    inst = I.make_instance("gleich", 7, 3, 10, "zufall", "zufall", 9)
    assert inst.c.tolist() == costs and inst.b.tolist() == demand


def test_random_blocks_cover_every_period_and_are_cyclic_blocks():
    import tum_struktur as S
    for seed in range(30):
        M, c = I.random_blocks(tum_rng.SplitMix64(seed), 8, 6, 9)
        assert (M.sum(1) > 0).all() and ((c >= 1) & (c <= 9)).all()
        assert all(S.is_cyclic_block(M[:, j]) and 1 <= M[:, j].sum() <= 7 for j in range(6))


def test_length_costs_three_and_four():
    inst = I.make_instance("zwei", 7, 2, 10, "laenge", "eins", 1)
    assert inst.c.tolist() == [3] * 7 + [4] * 7


def test_parse_vector_pads_truncates_and_rejects():
    v, note = I.parse_vector("1, 2;3 4", 4, 0, 50)
    assert v.tolist() == [1, 2, 3, 4] and note is None
    v, note = I.parse_vector("5", 3, 0, 50)
    assert v.tolist() == [5, 1, 1] and "1 Werte" in note
    v, note = I.parse_vector("1,2,3,4", 2, 0, 50)
    assert v.tolist() == [1, 2] and "überzähligen" in note
    for bad in ("a,1", "1,51", "-1"):
        with pytest.raises(ValueError):
            I.parse_vector(bad, 3, 0, 50)


def test_invalid_hand_input_falls_back_to_ones_with_a_note():
    inst = I.make_instance("gleich", 5, 3, 10, "hand", "hand", 1, cost_text="x", demand_text="99")
    assert inst.c.tolist() == [1] * 5 and inst.b.tolist() == [1] * 5
    assert len(inst.notes) == 2 and all("nicht lesbar" in n for n in inst.notes)


def test_block_length_is_clamped_to_t_minus_one():
    inst = I.make_instance("gleich", 5, 8, 10, "eins", "eins", 1)
    assert inst.M.sum(0).tolist() == [4] * 5


def test_fixed_families_ignore_t():
    assert I.make_instance("k4", 20, 2, 10, "eins", "eins", 1).t == 6
    assert I.make_instance("dreierring", 20, 2, 10, "eins", "eins", 1).t == 3


def test_k4_every_period_in_two_shifts_every_pair_shares_one():
    for key in ("k4", "k4eins"):
        M = I.matrix_for(key, 6, 2)
        assert M.sum(1).tolist() == [2] * 6
        pairs = sorted(tuple(int(j) for j in np.nonzero(M[p])[0]) for p in range(6))
        assert pairs == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def test_shift_label_follows_the_block_direction():
    M = I.matrix_for("gleich", 7, 5)
    assert I.shift_label(M, 5) == "S5: 5, 6, 0, 1, 2"


def test_network_matrix_on_a_path_and_a_star():
    # Pfad 0 -> 1 -> 2 -> 3 (Baumbögen zeigen vom Elternknoten zum Kind); Bogen (0, 2) nutzt die ersten zwei vorwärts
    M = I.network_matrix([None, 0, 1, 2], [None, True, True, True], [(0, 2), (1, 3), (3, 0)])
    assert M.tolist() == [[1, 0, -1], [1, 1, -1], [0, 1, -1]]
    # Stern mit Mitte 0: Weg 1 -> 2 geht erst rückwärts, dann vorwärts
    M = I.network_matrix([None, 0, 0, 0], [None, True, True, True], [(1, 2)])
    assert M[:, 0].tolist() == [-1, 1, 0]


# ----------------------------------------------------------------------------------------------- LP und ganzzahlig

def test_solve_lp_three_of_five(three_of_five):
    M, c, b = three_of_five
    r = C.solve_lp(M, c, b)
    assert r.value == pytest.approx(5 / 3) and np.allclose(r.x, 1 / 3)
    assert C.solve_lp(M, c, b, total=1) is None                      # eine Schicht deckt nur 3 von 5 Perioden
    two = C.solve_lp(M, c, b, total=2)
    assert two.value == pytest.approx(2) and C.is_integral(two.x)


def test_solve_lp_upper_bounds(three_of_five):
    M, c, b = three_of_five
    assert C.solve_lp(M, c, b, upper=[0] * 5) is None
    assert C.solve_lp(M, c, b, upper=[1] * 5).value == pytest.approx(5 / 3)


def test_solve_ip_three_of_five(three_of_five):
    M, c, b = three_of_five
    r = C.solve_ip(M, c, b)
    assert r.status == "optimal" and r.value == 2 and C.check_cover(M, b, r.x)


def test_exact_triangle_lp_feasible_integer_infeasible(triangle):
    b, c = np.ones(3, dtype=np.int64), np.ones(3, dtype=np.int64)
    lp = C.solve_lp(triangle, c, b, exact=True)
    assert np.allclose(lp.x, 0.5)
    assert C.solve_ip(triangle, c, b, exact=True).status == "unzulaessig"


def test_check_cover_rules():
    M = np.array([[1, 0], [1, 1]])
    b = np.array([1, 2])
    assert C.check_cover(M, b, [1, 1])
    assert not C.check_cover(M, b, [1, 0])
    assert not C.check_cover(M, b, [2, -1])
    assert C.check_cover(M, b, [2, 0]) and not C.check_cover(M, b, [2, 0], exact=True)


def test_exact_certificate_gives_fractions(four_of_five):
    M, c, b = four_of_five
    lp = C.solve_lp(M, c, b)
    x, value = C.exact_certificate(M, c, b, lp)
    assert value == F(20, 3) and sum(x) == F(7, 3)


def test_exact_certificate_rejects_a_wrong_dual(four_of_five):
    M, c, b = four_of_five
    lp = C.solve_lp(M, c, b)
    wrong = C.LPResult(lp.value, lp.x, np.zeros(5))
    assert C.exact_certificate(M, c, b, wrong) is None
    assert C.exact_certificate(M, c, b, C.LPResult(lp.value, lp.x * 0, lp.dual)) is None


# ----------------------------------------------------------------------------------------------- die Rundungen

def test_round_value_up_to_the_cost_unit():
    assert C.round_value(5 / 3) == 2
    assert C.round_value(2 + 1e-9) == 2
    assert C.round_value(2.001) == 3
    assert C.round_value(7.0, 3) == 9
    assert C.common_cost([3, 3, 3]) == 3 and C.common_cost([1, 2]) == 1


def test_sum_targets():
    assert C.sum_targets([1 / 3] * 5) == [1, 2]
    assert C.sum_targets([1.0, 1.0]) == [2]


def test_sum_rule_three_of_five(three_of_five):
    M, c, b = three_of_five
    br = C.sum_branches(M, c, b, [1 / 3] * 5)
    assert [(x.total, x.value is None) for x in br] == [(1, True), (2, False)]
    rule = C.choose_branch(br)
    assert rule.bound == pytest.approx(2) and int(rule.solution.sum()) == 2


def test_sum_rule_rounding_down_wins(four_of_five):
    M, c, b = four_of_five
    br = C.sum_branches(M, c, b, C.solve_lp(M, c, b).x)
    assert [(x.total, round(x.value, 6), x.integral) for x in br] == [(2, 7.0, True), (3, 8.0, True)]
    rule = C.choose_branch(br)
    assert rule.bound == pytest.approx(7) and int(c @ rule.solution) == 7


def test_sum_rule_gives_only_a_bound_for_k4():
    M = I.matrix_for("k4eins", 6, 2)
    one = np.ones(4, dtype=np.int64)
    br = C.sum_branches(M, one, np.ones(6), C.solve_lp(M, one, np.ones(6)).x)
    rule = C.choose_branch(br)
    assert rule.solution is None and rule.bound == pytest.approx(2)


def test_choose_branch_tie_prefers_the_integral_branch_and_reports_the_other():
    br = [C.Branch(2, 5.0, np.array([0.5, 1.5]), False), C.Branch(3, 5.0, np.array([1.0, 2.0]), True)]
    assert C.choose_branch(br).solution.tolist() == [1, 2]
    br = [C.Branch(2, 5.0, np.array([0.5, 1.5]), False), C.Branch(3, 6.0, np.array([1.0, 2.0]), True)]
    rule = C.choose_branch(br)
    assert rule.solution is None and rule.bound == 5.0 and rule.other.tolist() == [1, 2]
    assert C.choose_branch([C.Branch(1, None, None, False)]).bound is None


def test_ceil_and_prune_three_of_five(three_of_five):
    M, c, b = three_of_five
    up = C.ceil_solution([1 / 3] * 5)
    assert up.tolist() == [1] * 5
    short = C.prune_cover(M, c, b, up)
    assert short.tolist() == [0, 0, 1, 0, 1]                           # teuerste zuerst, bei Gleichstand die kleinste Nummer
    assert C.check_cover(M, b, short)


def test_prune_removes_the_expensive_shifts_first(four_of_five):
    M, c, b = four_of_five
    # aufgerundete LP-Lösung (1, 1, 2, 1, 0), Kosten 14. Von Hand: Schicht 1 fällt ganz weg, Schicht 2 einmal; 0 und 3 werden gebraucht.
    short = C.prune_cover(M, c, b, [1, 1, 2, 1, 0])
    assert short.tolist() == [1, 0, 1, 1, 0] and int(c @ short) == 8
    assert C.check_cover(M, b, short)


def test_ceil_ignores_rounding_noise():
    assert C.ceil_solution([1 + 1e-9, 0.0, 0.2]).tolist() == [1, 0, 1]


def test_compare_roundings_four_of_five(four_of_five):
    M, c, b = four_of_five
    r = C.compare_roundings(M, c, b)
    assert r.ip.value == 7 and r.value_rounded == 7 and int(c @ r.sum_rule.solution) == 7
    assert int(c @ r.ceiled) == 14 and int(c @ r.pruned) == 8


def test_compare_roundings_exact_has_no_solution_rounding(triangle):
    r = C.compare_roundings(triangle, np.ones(3, dtype=np.int64), np.ones(3, dtype=np.int64), exact=True)
    assert r.ceiled is None and r.pruned is None and r.ip.status == "unzulaessig"
    assert [b.value for b in r.branches] == [None, None] and r.sum_rule.bound is None


def test_compare_roundings_infeasible_lp():
    M = np.array([[1, 0], [0, 0]])                                     # Periode 1 wird von keiner Schicht gedeckt
    r = C.compare_roundings(M, np.ones(2, dtype=np.int64), np.array([1, 1]))
    assert r.lp is None and r.ip.status == "unzulaessig" and r.branches == ()


def test_worst_case_at_the_slider_maximum_finishes():
    import tum_evaluation as ev
    s = ev.Settings(family="zwei", t=24, k=8, m=20, cost_mode="zufall", demand_mode="zufall", seed=3)
    a = ev.analyse(s)
    assert a.rounding.ip.status == "optimal" and a.inst.n == 48
