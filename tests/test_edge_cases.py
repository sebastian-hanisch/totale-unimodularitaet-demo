"""Randfälle der Kernroutinen: kleinste Größen, Bedarf 0, ganzzahlige Summe, Periode ohne Schicht."""

import numpy as np
import pytest

import tum_core as C
import tum_evaluation as ev
import tum_struktur as S
import tum_tu as T


def test_one_by_one():
    M = np.array([[1]])
    r = C.compare_roundings(M, np.array([1]), np.array([3]))
    assert r.ip.value == 3 and r.value_rounded == 3 and int(r.sum_rule.solution[0]) == 3
    assert T.tu_test(M).status == "tu" and S.row_order(M)[0] == [0]


def test_two_shifts_two_periods():
    M = np.array([[1, 0], [0, 1]])
    r = C.compare_roundings(M, np.array([1, 1]), np.array([3, 0]))
    assert r.ip.value == 3 and C.is_integral(r.lp.x)
    assert ev.verdict_rounding(lp_feasible=True, lp_integral=True, ip_status="optimal", ip_value=3, value_rounded=3, equal_costs=True,
                               sum_cost=3, bound=3.0, blind_cost=3, pruned_cost=3)[1].endswith("hier ist nichts zu runden.")


def test_zero_demand():
    M = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]])
    r = C.compare_roundings(M, np.ones(3, dtype=int), np.zeros(3, dtype=int))
    assert r.ip.value == 0 and r.value_rounded == 0 and int(r.pruned.sum()) == 0
    assert [b.total for b in r.branches] == [0]                              # ganzzahlige Summe: nur ein Zweig


def test_one_row_and_one_column_matrices_are_tu():
    for M in (np.ones((1, 4), dtype=np.int64), np.ones((4, 1), dtype=np.int64), np.zeros((2, 2), dtype=np.int64)):
        assert T.tu_test(M).status == "tu"
        assert T.det_witness(M)[0] is None


def test_period_without_shift_is_reported():
    M = np.array([[1, 1], [0, 0]])
    a = ev.analyse_instance(ev.I.Instance(M, np.array([1, 1]), np.array([1, 1])))
    assert a.rounding.lp is None and a.certificate is None and ev.lp_value_text(a) == "unzulässig"
    assert "Schon das LP ist unzulässig" in ev.verdict_for(a)[1]
    assert "schon das LP unzulässig" in ev.assumptions_for(a)[1]                 # auch wenn die Matrix TU ist


def test_exact_with_no_solution_at_all():
    M = np.array([[1], [0]])
    a = ev.analyse_instance(ev.I.Instance(M, np.array([1]), np.array([1, 1]), True))
    assert a.rounding.lp is None


def test_series_stops_at_the_time_budget():
    s = ev.run_series(ev.I.matrix_for("geteilt", 8, 2), 3, 50, budget_s=-1)
    assert s.checked == 0 and s.requested == 50 and s.fails == 0


def test_ip_time_limit_reports_undetermined(monkeypatch):
    import tum_core

    class Result:
        status, x = 1, None

    monkeypatch.setattr(tum_core, "milp", lambda *a, **k: Result())
    assert tum_core.solve_ip(np.eye(2, dtype=int), np.ones(2), np.ones(2)).status == "nicht bestimmt"


@pytest.mark.parametrize("text", ["", "0, 9", "a", "1\n2\n3\n0\n1\n2\n3\n0\n1\n2\n3\n0\n1"])
def test_custom_columns_are_validated(text):
    import tum_examples as E
    with pytest.raises(ValueError):
        E.parse_custom(text, 4)


def test_custom_columns_parse():
    import tum_examples as E
    M = E.parse_custom("0, 1\n1;2\n 0 2 ", 3)
    assert M.tolist() == [[1, 0, 1], [1, 1, 0], [0, 1, 1]]
