"""Stufen des TU-Tests und der Bau eines Bedarfs aus einem Zeugen (Handwerte)."""

import numpy as np
import pytest

import tum_core as C
import tum_instances as I
import tum_rng
import tum_tu as T


def test_bareiss_determinant():
    assert T.bareiss_det([[1, 0, 1], [1, 1, 0], [0, 1, 1]]) == 2
    assert T.bareiss_det([[0, 1], [1, 0]]) == -1
    assert T.bareiss_det([[1, 2], [2, 4]]) == 0
    assert T.bareiss_det([]) == 1
    assert T.bareiss_det(I.matrix_for("gleich", 7, 5)) == 5


def test_two_coloring_even_and_odd_cycle(triangle):
    assert T.two_coloring(triangle) is None
    color = T.two_coloring(I.matrix_for("gleich", 4, 2))
    assert color is not None and all(color[p] != color[(p + 1) % 4] for p in range(4))
    assert T.two_coloring(I.matrix_for("gleich", 7, 3)) is None        # drei Einsen je Spalte


def test_structure_reason_names_the_theorem(triangle):
    assert "Intervallmatrix" in T.structure_reason(I.matrix_for("intervall", 7, 2))
    assert "bipartit" in T.structure_reason(I.matrix_for("gleich", 24, 2))
    assert T.structure_reason(triangle) is None


def test_odd_cycle_witness_sizes(triangle):
    w, done = T.odd_cycle_witness(triangle)
    assert done and len(w.rows) == 3 and abs(w.det) == 2
    w, _ = T.odd_cycle_witness(I.matrix_for("gleich", 9, 2))
    assert len(w.rows) == 9
    assert T.odd_cycle_witness(I.matrix_for("gleich", 4, 2)) == (None, True)
    assert T.odd_cycle_witness(I.matrix_for("gleich", 9, 2), budget=2) == (None, False)


def test_det_witness_five_of_seven_matches_the_hand_example():
    w, seen, done = T.det_witness(I.matrix_for("gleich", 7, 5))
    assert done and w.rows == (0, 1, 3) and w.cols == (1, 3, 4) and abs(w.det) == 2


def test_det_witness_two_of_four_and_interval_find_nothing():
    for M in (I.matrix_for("gleich", 4, 2), I.matrix_for("intervall", 7, 2)):
        w, seen, done = T.det_witness(M)
        assert w is None and done and seen == T.count_submatrices(*M.shape)


def test_det_witness_budget_skips_sizes():
    w, seen, done = T.det_witness(I.matrix_for("gleich", 9, 2), budget=100)
    assert w is None and not done and seen <= 100


def test_count_submatrices():
    assert T.count_submatrices(3, 3) == 9 + 1
    assert T.count_submatrices(12, 12) == 2704011


def test_ghouila_houri_on_the_triangle(triangle):
    assert T.ghouila_houri(triangle) == (0, 1, 2)
    assert T.ghouila_houri(I.matrix_for("gleich", 4, 2)) is None
    with pytest.raises(ValueError):
        T.ghouila_houri(np.zeros((14, 2), dtype=np.int64))


def test_signing(triangle):
    assert T.signing(triangle, (0, 1)) is not None
    assert T.signing(triangle, (0, 1, 2)) is None
    assert T.signing(I.matrix_for("intervall", 7, 2), (0, 2, 3, 5)) is not None


def test_tu_test_three_outcomes():
    assert T.tu_test(I.matrix_for("intervall", 7, 2)).status == "tu"
    res = T.tu_test(I.matrix_for("gleich", 7, 5))
    assert res.status == "nicht_tu" and res.method == "Kreissuche" and abs(res.witness.det) == 2
    # Netzwerkmatrix mit -1 und 15 Knoten: 14 Zeilen, 20 Spalten; zu groß für die vollständigen Stufen: offen
    parent, down, arcs = I.random_tree_arcs(tum_rng.SplitMix64(1), 15, 20)
    M = I.network_matrix(parent, down, arcs)
    assert (M < 0).any()
    res = T.tu_test(M)
    assert res.status == "offen" and res.witness is None


def test_tu_test_by_determinants_when_the_cycle_search_finds_nothing():
    parent, down, arcs = I.random_tree_arcs(tum_rng.SplitMix64(3), 6, 6)
    res = T.tu_test(I.network_matrix(parent, down, arcs))
    assert res.status == "tu" and res.method == "Determinanten"


def test_tu_test_signed_matrix_with_witness():
    res = T.tu_test(np.array([[1, 1], [-1, 1]]))
    assert res.status == "nicht_tu" and res.witness.det == 2


def test_tu_test_entry_above_one():
    res = T.tu_test(np.array([[2, 0]]))
    assert res.status == "nicht_tu" and res.witness.det == 2


def test_tu_test_falls_back_to_ghouila_houri(monkeypatch):
    monkeypatch.setattr(T, "odd_cycle_witness", lambda M, budget=0: (None, False))
    monkeypatch.setattr(T, "DET_LIMIT", 0)
    res = T.tu_test(I.matrix_for("gleich", 7, 5))
    assert res.status == "nicht_tu" and res.method == "Ghouila-Houri" and res.bad_lines is not None
    assert res.witness is not None and abs(res.witness.det) >= 2
    M = I.matrix_for("gleich", 7, 5)
    assert abs(T.bareiss_det(M[np.ix_(res.witness.rows, res.witness.cols)])) >= 2


def test_tu_test_ghouila_houri_on_columns(monkeypatch):
    monkeypatch.setattr(T, "odd_cycle_witness", lambda M, budget=0: (None, False))
    monkeypatch.setattr(T, "DET_LIMIT", 0)
    M = I.matrix_for("geteilt", 14, 2)[:, :9]                          # 14 Zeilen, 9 Spalten: Prüfung über die Spalten
    res = T.tu_test(M)
    assert res.method == "Ghouila-Houri" and (res.status == "tu" or res.bad_axis == "Spalten")
    if res.witness is not None:
        assert abs(T.bareiss_det(M[np.ix_(res.witness.rows, res.witness.cols)])) >= 2


def test_witness_to_instance_five_of_seven():
    """Handrechnung: Zeilen 0, 1, 3 treffen die Schichten 0..6 genau 3, 2, 1, 2, 2, 2, 3 mal; außerhalb der Spalten 1, 3, 4 kommt 1 dazu."""
    M = I.matrix_for("gleich", 7, 5)
    w = T.Witness((0, 1, 3), (1, 3, 4), 2)
    con = T.witness_to_instance(M, w)
    assert con.b.tolist() == [1, 1, 0, 1, 0, 0, 0]
    assert con.c.tolist() == [4, 2, 2, 2, 2, 3, 4]
    assert con.value == 3
    lp = C.solve_lp(M, con.c, con.b)
    assert lp.value == pytest.approx(3) and lp.x == pytest.approx([float(v) for v in con.x])
    assert C.solve_ip(M, con.c, con.b).value == 4


def test_witness_to_instance_triangle(triangle):
    w, _, _ = T.det_witness(triangle)
    con = T.witness_to_instance(triangle, w)
    assert con.b.tolist() == [1, 1, 1] and con.c.tolist() == [2, 2, 2] and con.value == 3
    assert C.solve_ip(triangle, con.c, con.b).value == 4


def test_witness_to_instance_only_for_zero_one():
    with pytest.raises(ValueError):
        T.witness_to_instance(np.array([[1, 1], [-1, 1]]), T.Witness((0, 1), (0, 1), 2))
