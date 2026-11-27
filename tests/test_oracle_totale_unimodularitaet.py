"""Orakel mit anderem Rechenweg: alle Ecken in exakter Bruchrechnung, ganzzahlige Aufzählung, Bruch-Determinanten, alle Vorzeichenwahlen,
alle Spaltenreihenfolgen und networkx. Nichts davon benutzt die geprüften Rechenwege. Die Orakel sind zuerst am Dreierring geprüft."""

import itertools
from fractions import Fraction as F
from math import ceil

import numpy as np
import pytest

import tum_core as C
import tum_instances as I
import tum_rng
import tum_struktur as S
import tum_tu as T

nx = pytest.importorskip("networkx")


# ----------------------------------------------------------------------------------------------- Orakel-Werkzeuge

def frac_det(rows):
    a = [[F(int(v)) for v in r] for r in rows]
    n, d = len(a), F(1)
    for k in range(n):
        piv = next((i for i in range(k, n) if a[i][k]), None)
        if piv is None:
            return F(0)
        if piv != k:
            a[k], a[piv] = a[piv], a[k]
            d = -d
        d *= a[k][k]
        for i in range(k + 1, n):
            f = a[i][k] / a[k][k]
            a[i] = [u - f * v for u, v in zip(a[i], a[k])]
    return d


def frac_solve(A, b):
    n = len(A)
    a = [[F(int(v)) for v in A[i]] + [F(int(b[i]))] for i in range(n)]
    for k in range(n):
        piv = next((i for i in range(k, n) if a[i][k]), None)
        if piv is None:
            return None
        a[k], a[piv] = a[piv], a[k]
        a[k] = [v / a[k][k] for v in a[k]]
        for i in range(n):
            if i != k and a[i][k]:
                a[i] = [u - a[i][k] * v for u, v in zip(a[i], a[k])]
    return [r[n] for r in a]


def all_vertices(M, b, total=None, exact=False):
    """Alle Ecken von {x >= 0, M x >= b (oder =) [, Summe x = total]} durch Aufzählen aller Mengen straffer Zeilen."""
    M = [[int(v) for v in row] for row in M]
    n = len(M[0])
    rows = [(row, int(v)) for row, v in zip(M, b)] + [([int(i == j) for i in range(n)], 0) for j in range(n)]
    eq = [] if total is None else [([1] * n, int(total))]
    found = set()
    for tight in itertools.combinations(range(len(rows)), n - len(eq)):
        system = eq + [rows[i] for i in tight]
        x = frac_solve([r for r, _ in system], [v for _, v in system])
        if x is None or any(v < 0 for v in x):
            continue
        cover = [sum(a * v for a, v in zip(row, x)) for row in M]
        if any((c != int(bi)) if exact else (c < int(bi)) for c, bi in zip(cover, b)):
            continue
        if total is not None and sum(x) != total:
            continue
        found.add(tuple(x))
    return sorted(found)


def lp_oracle(M, c, b, total=None, exact=False):
    vs = all_vertices(M, b, total, exact)
    if not vs:
        return None
    best = min(sum(int(ci) * v for ci, v in zip(c, x)) for x in vs)
    return best, [x for x in vs if sum(int(ci) * v for ci, v in zip(c, x)) == best]


def ip_oracle(M, c, b, exact=False):
    """Aufzählung aller x aus {0..max b}^n (mehr als max b je Schicht ist bei positiven Kosten nie nötig)."""
    top = int(max(b)) if len(b) else 0
    best = None
    for x in itertools.product(range(top + 1), repeat=M.shape[1]):
        cover = M @ np.array(x)
        if np.all(cover == b) if exact else np.all(cover >= b):
            value = int(np.dot(c, x))
            best = value if best is None else min(best, value)
    return best


def all_witnesses(M):
    out = []
    for k in range(1, min(M.shape) + 1):
        for R in itertools.combinations(range(M.shape[0]), k):
            for Cc in itertools.combinations(range(M.shape[1]), k):
                d = frac_det(M[np.ix_(R, Cc)])
                if abs(d) >= 2:
                    out.append((k, R, Cc))
        if out:
            return out
    return out


def gh_oracle(M):
    """TU nach Ghouila-Houri durch Probieren aller Vorzeichen für jede Zeilenmenge."""
    for k in range(1, M.shape[0] + 1):
        for R in itertools.combinations(range(M.shape[0]), k):
            if not any(np.all(np.abs(np.array(signs) @ M[list(R)]) <= 1) for signs in itertools.product((1, -1), repeat=k)):
                return False
    return True


def rows_ok(M, order, cyclic):
    for row in M:
        r = [int(row[j]) for j in order]
        changes = sum(1 for i in range(len(r)) if r[i] and (i == 0 or not r[i - 1]))
        if cyclic and r and r[0] and r[-1] and changes > 1:
            changes -= 1
        if changes > 1:
            return False
    return True


def random_01(rng, m, n, density=50):
    return np.array([[1 if rng.below(100) < density else 0 for _ in range(n)] for _ in range(m)], dtype=np.int64)


def test_oracles_on_the_triangle():
    tri = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]])
    value, opt = lp_oracle(tri, [1, 1, 1], [1, 1, 1])
    assert value == F(3, 2) and opt == [(F(1, 2),) * 3]
    assert ip_oracle(tri, [1, 1, 1], [1, 1, 1]) == 2
    assert not gh_oracle(tri) and all_witnesses(tri)[0][0] == 3
    assert rows_ok(tri, [0, 1, 2], True) and not rows_ok(tri, [0, 1, 2], False)


# ----------------------------------------------------------------------------------------------- LP, IP, Rundungen

def test_lp_and_ip_against_vertex_enumeration_and_brute_force():
    for seed in range(60):
        rng = tum_rng.SplitMix64(1000 + seed)
        t, n = 3 + rng.below(3), 3 + rng.below(3)
        M = random_01(rng, t, n)
        c = np.array([1 + rng.below(4) for _ in range(n)])
        b = np.array([rng.below(4) for _ in range(t)])
        exact = seed % 3 == 0
        ref = lp_oracle(M, c, b, exact=exact)
        got = C.solve_lp(M, c, b, exact=exact)
        if ref is None:
            assert got is None, seed
            continue
        assert got.value == pytest.approx(float(ref[0])), seed
        ip = C.solve_ip(M, c, b, exact=exact)
        brute = ip_oracle(M, c, b, exact=exact)
        assert (ip.status == "unzulaessig") if brute is None else (ip.value == brute), seed


def test_sum_branches_against_vertex_enumeration():
    for seed in range(40):
        rng = tum_rng.SplitMix64(2000 + seed)
        t = 4 + rng.below(2)
        M = I.matrix_for("gleich", t, 2 + rng.below(t - 2))
        c = np.array([1 + rng.below(5) for _ in range(t)])
        b = np.array([rng.below(4) for _ in range(t)])
        lp = C.solve_lp(M, c, b)
        for br in C.sum_branches(M, c, b, lp.x):
            ref = lp_oracle(M, c, b, total=br.total)
            assert (br.value is None) == (ref is None), (seed, br.total)
            if ref is not None:
                assert br.value == pytest.approx(float(ref[0])), (seed, br.total)


def test_row_form_every_vertex_with_fixed_sum_is_integral_and_the_sum_rule_is_optimal():
    """Satz zur Zeilenform: bei fester Summe ist jede Ecke ganzzahlig (alle Ecken aufgezählt, auch bei =)."""
    for seed in range(60):
        rng = tum_rng.SplitMix64(3000 + seed)
        t = 4 + rng.below(3)
        k = 1 + rng.below(t - 1)
        starts = sorted({rng.below(t) for _ in range(2 + rng.below(t))})     # Teilmenge gleich langer Blöcke
        M = I.sets_matrix(t, [{(s + i) % t for i in range(k)} for s in starts])
        assert S.row_order(M)[0] is not None
        b = np.array([rng.below(3) for _ in range(t)])
        exact = seed % 4 == 0
        for total in range(0, 7):
            assert all(v.denominator == 1 for x in all_vertices(M, b, total, exact) for v in x), (seed, total)
        if (M.sum(1) == 0).any():
            continue
        c = np.array([1 + rng.below(6) for _ in range(M.shape[1])])
        lp = C.solve_lp(M, c, b, exact=exact)
        if lp is None:
            continue
        rule = C.choose_branch(C.sum_branches(M, c, b, lp.x, exact))
        brute = ip_oracle(M, c, b, exact=exact)
        if brute is None:
            assert rule.solution is None, seed
        else:
            assert int(c @ rule.solution) == brute, seed


def test_one_block_per_shift_equal_costs_rounding_up_is_optimal():
    """Satz zu einem Block je Schicht: Aufzählung statt MILP, Ecken statt HiGHS; dazu das Verfahren aus dem Beweis."""
    checked = nested = 0
    for seed in range(120):
        rng = tum_rng.SplitMix64(4000 + seed)
        t, m = 3 + rng.below(3), 2 + rng.below(4)
        M, _ = I.random_blocks(rng, t, m)
        b = np.array([rng.below(4) for _ in range(t)])
        upper = [None if rng.below(3) == 0 else rng.below(4) for _ in range(m)]
        vs = all_vertices(np.vstack([M, [[-int(i == j) for i in range(m)] for j, u in enumerate(upper) if u is not None]]) if any(u is not None for u in upper) else M,
                          list(b) + [-u for u in upper if u is not None])
        box = [range(0, (4 if u is None else u + 1)) for u in upper]
        best = min((sum(x) for x in itertools.product(*box) if np.all(M @ np.array(x) >= b)), default=None)
        if not vs:
            assert best is None
            continue
        z = min(sum(x) for x in vs)
        assert best == ceil(z), (seed, z, best)
        steps = S.solve_by_proof(M, b, list(range(t)), upper=upper)
        assert int(steps.solution.sum()) == best and np.all(M @ steps.solution >= b)
        assert all(u is None or v <= u for u, v in zip(upper, steps.solution))
        checked += 1
        nested += S.has_nested(M)
    assert checked >= 60 and nested >= 20


def test_one_block_per_shift_counter_example_needs_the_assumption():
    M = I.matrix_for("k4eins", 6, 2)
    b = np.ones(6, dtype=int)
    assert min(sum(x) for x in all_vertices(M, b)) == 2 and ip_oracle(M, np.ones(4), b) == 3


def test_nested_blocks_keep_a_fractional_vertex_after_the_rounded_row():
    """Beispiel „ineinander liegend“: mit der Zeile Summe >= 2 stimmt der Wert, eine gebrochene Ecke bleibt."""
    import tum_examples as E
    M = E.NESTED.instance().M
    vs = all_vertices(np.vstack([M, np.ones(4, dtype=int)]), [1, 1, 1, 1, 2])
    assert any(v.denominator != 1 for x in vs for v in x)
    assert min(sum(x) for x in vs) == 2
    sum2 = all_vertices(M, [1] * 4, total=2)
    assert any(any(v.denominator != 1 for v in x) for x in sum2) and any(all(v.denominator == 1 for v in x) for x in sum2)


# ----------------------------------------------------------------------------------------------- TU-Test

def test_det_witness_and_ghouila_houri_against_brute_force():
    nontu = 0
    for seed in range(400):
        rng = tum_rng.SplitMix64(5000 + seed)
        M = random_01(rng, 2 + rng.below(4), 2 + rng.below(4), 30 + rng.below(50))
        ref = all_witnesses(M)
        w, _, complete = T.det_witness(M)
        assert complete
        assert (w is None) == (not ref) == gh_oracle(M) == (T.ghouila_houri(M) is None), seed
        if ref:
            nontu += 1
            assert (len(w.rows), w.rows, w.cols) == min(ref), seed          # kleinste Größe, dann lexikografisch
        cycle, _ = T.odd_cycle_witness(M)
        if cycle is not None:
            assert ref and abs(frac_det(M[np.ix_(cycle.rows, cycle.cols)])) == 2, seed
        res = T.tu_test(M)
        assert res.status == ("nicht_tu" if ref else "tu"), seed
        if res.witness is not None:
            assert abs(frac_det(M[np.ix_(res.witness.rows, res.witness.cols)])) >= 2
    assert nontu >= 20


def test_two_coloring_against_networkx():
    checked = 0
    for seed in range(200):
        rng = tum_rng.SplitMix64(6000 + seed)
        n = 3 + rng.below(5)
        edges = sorted({tuple(sorted((rng.below(n), rng.below(n)))) for _ in range(2 + rng.below(8))} - {(i, i) for i in range(n)})
        if not edges:
            continue
        M = np.zeros((n, len(edges)), dtype=np.int64)
        for j, (u, v) in enumerate(edges):
            M[u, j] = M[v, j] = 1
        G = nx.Graph(edges)
        G.add_nodes_from(range(n))
        assert (T.two_coloring(M) is not None) == nx.is_bipartite(G), seed
        assert (T.tu_test(M).status == "tu") == nx.is_bipartite(G), seed       # ungerichtete Inzidenz: TU genau bei bipartit
        checked += 1
    assert checked > 150


def test_order_search_against_all_permutations():
    found = missing = 0
    for seed in range(300):
        rng = tum_rng.SplitMix64(7000 + seed)
        M = random_01(rng, 2 + rng.below(5), 2 + rng.below(5), 30 + rng.below(40))
        cyclic = seed % 2 == 0
        ref = any(rows_ok(M, p, cyclic) for p in itertools.permutations(range(M.shape[1])))
        order, complete = S.row_order(M, cyclic=cyclic)
        assert complete and (order is not None) == ref, (seed, M.tolist())
        if order is not None:
            assert rows_ok(M, order, cyclic)
        found += ref
        missing += not ref
    assert found > 100 and missing > 30                            # beide Ausgänge kommen oft genug vor


def test_structure_theorems_never_claim_too_much():
    """Wo die Stufe „Struktur“ TU sagt, findet die Bruch-Aufzählung keinen Zeugen."""
    hits = 0
    for seed in range(200):
        rng = tum_rng.SplitMix64(8000 + seed)
        M = random_01(rng, 3 + rng.below(3), 3 + rng.below(3), 30 + rng.below(40))
        if T.structure_reason(M):
            hits += 1
            assert not all_witnesses(M), (seed, M.tolist())
    assert hits > 40


def test_network_matrices_have_no_witness():
    negative = 0
    for seed in range(40):
        rng = tum_rng.SplitMix64(9000 + seed)
        parent, down, arcs = I.random_tree_arcs(rng, 4 + rng.below(3), 3 + rng.below(3))
        M = I.network_matrix(parent, down, arcs)
        # Gegenprobe zum Eintrag: gerichteter Baumweg mit networkx
        G = nx.Graph()
        tree = {}
        for v in range(1, len(parent)):
            a = (parent[v], v) if down[v] else (v, parent[v])
            G.add_edge(*a)
            tree[frozenset(a)] = (v - 1, a)
        for j, (u, w) in enumerate(arcs):
            column = [0] * (len(parent) - 1)
            path = nx.shortest_path(G, u, w)
            for p, q in zip(path, path[1:]):
                row, a = tree[frozenset((p, q))]
                column[row] = 1 if a == (p, q) else -1
            assert M[:, j].tolist() == column, (seed, j)
        assert not all_witnesses(M) and T.tu_test(M).status == "tu", seed
        negative += bool((M < 0).any())
    assert negative > 20


def test_witness_instance_has_exactly_one_lp_optimum_which_is_fractional():
    built = 0
    for seed in range(300):
        rng = tum_rng.SplitMix64(10000 + seed)
        M = random_01(rng, 3 + rng.below(2), 3 + rng.below(3), 40 + rng.below(30))
        w, _, _ = T.det_witness(M)
        if w is None:
            continue
        con = T.witness_to_instance(M, w)
        value, optima = lp_oracle(M, con.c, con.b)
        assert value == con.value and optima == [tuple(con.x)], seed
        assert any(v.denominator != 1 for v in con.x)
        assert ip_oracle(M, con.c, con.b) >= con.value + 1, seed
        built += 1
    assert built > 30


# ----------------------------------------------------------------------------------------------- vorgerechnete Kästen

def test_cover_numbers_by_dynamic_programming_against_the_integer_programme():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import tum_make_tables as mt

    for t, values in ((7, 2), (8, 3)):
        M = I.matrix_for("geteilt", t, 2)
        opt = mt.cover_numbers(M, values)
        for code in range(0, values ** t, 97):
            b = np.array([(code // values ** p) % values for p in range(t)])
            assert opt[code] == C.solve_ip(M, np.ones(t), b).value, code
    # winzig: gegen die Aufzählung
    M = I.matrix_for("k4", 6, 2)
    opt = mt.cover_numbers(M, 3)
    for code in range(0, 3 ** 6, 11):
        b = np.array([(code // 3 ** p) % 3 for p in range(6)])
        assert opt[code] == ip_oracle(M, np.ones(4), b)


def test_rotation_classes_partition_the_box():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import tum_make_tables as mt

    classes = list(mt.rotation_classes(6, 3))
    assert sum(size for _, size in classes) == 3 ** 6
    seen = set()
    for code, size in classes:
        digits = [(code // 3 ** p) % 3 for p in range(6)]
        orbit = {tuple(digits[i:] + digits[:i]) for i in range(6)}
        assert len(orbit) == size and not orbit & seen
        seen |= orbit
