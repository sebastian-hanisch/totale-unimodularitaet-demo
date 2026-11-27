"""Test auf totale Unimodularität mit drei Ausgängen (nicht TU mit Zeuge, TU, offen) und der Bau eines Bedarfs aus einem Zeugen.

Stufen: 1. Strukturen, für die ein Satz TU garantiert (Intervallmatrix, Inzidenzmatrix eines bipartiten Graphen), 2. Suche nach einem
ungeraden Kreis, 3. alle quadratischen Teilmatrizen der Größe nach, 4. Kriterium von Ghouila-Houri. Die Stufen 3 und 4 sind
vollständige, aber exponentielle Prüfungen und laufen nur bis zu festen Größen; die Stufe 2 findet nur eine Art von Zeugen."""

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

import tum_struktur

CYCLE_BUDGET = 300_000                # Suchknoten der Kreissuche
DET_LIMIT = 3_000_000                 # bis zu so vielen quadratischen Teilmatrizen (12×12: 2 704 011) wird vollständig geprüft
GH_MAX = 13                           # Ghouila-Houri bis zu so vielen Zeilen oder Spalten (3^13 Vorzeichenwahlen)
RESTRICTED_BUDGET = 1_500_000         # Teilmatrizen bei der Zeugensuche innerhalb der von Ghouila-Houri gefundenen Zeilen


def bareiss_det(rows) -> int:
    """Exakte ganzzahlige Determinante (Bareiss-Verfahren)."""
    a = [[int(v) for v in r] for r in rows]
    n = len(a)
    if n == 0:
        return 1
    sign, prev = 1, 1
    for k in range(n - 1):
        if a[k][k] == 0:
            for i in range(k + 1, n):
                if a[i][k] != 0:
                    a[k], a[i] = a[i], a[k]
                    sign = -sign
                    break
            else:
                return 0
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // prev
        prev = a[k][k]
    return sign * a[n - 1][n - 1]


@dataclass(frozen=True)
class Witness:
    rows: tuple[int, ...]
    cols: tuple[int, ...]
    det: int


# ----------------------------------------------------------------------------------------------- Stufe 1: Strukturen mit Satz

def two_coloring(M) -> list[int] | None:
    """Für eine 0/1-Matrix mit höchstens zwei Einsen je Spalte: Färbung der Zeilen, bei der jede Spalte mit zwei Einsen beide
    Farben trifft (die Zeilen sind die Knoten eines Graphen, die Spalten seine Kanten). None, wenn nicht möglich."""
    if np.any(M.sum(0) > 2):
        return None
    adj = [[] for _ in range(M.shape[0])]
    for j in range(M.shape[1]):
        ends = np.nonzero(M[:, j])[0]
        if len(ends) == 2:
            u, v = int(ends[0]), int(ends[1])
            adj[u].append(v)
            adj[v].append(u)
    color = [-1] * M.shape[0]
    for start in range(M.shape[0]):
        if color[start] >= 0:
            continue
        color[start] = 0
        stack = [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if color[v] < 0:
                    color[v] = 1 - color[u]
                    stack.append(v)
                elif color[v] == color[u]:
                    return None
    return color


def structure_reason(M) -> str | None:
    """Ein Satz, der TU für diese 0/1-Matrix garantiert, oder None."""
    if all(tum_struktur.is_linear_block(M[:, j]) for j in range(M.shape[1])):
        return "Intervallmatrix: in jeder Spalte hängen die Einsen ohne Umlauf zusammen"
    if all(tum_struktur.is_linear_block(M[i]) for i in range(M.shape[0])):
        return "Intervallmatrix: in jeder Zeile hängen die Einsen ohne Umlauf zusammen"
    order, _ = tum_struktur.row_order(M, cyclic=False, budget=20_000)
    if order is not None:
        return "Intervallmatrix nach Umsortieren der Spalten: in jeder Zeile hängen die Einsen dann ohne Umlauf zusammen"
    order, _ = tum_struktur.column_order(M, cyclic=False, budget=20_000)
    if order is not None:
        return "Intervallmatrix nach Umsortieren der Zeilen: in jeder Spalte hängen die Einsen dann ohne Umlauf zusammen"
    if two_coloring(M) is not None:
        return "Inzidenzmatrix eines bipartiten Graphen: höchstens zwei Einsen je Spalte, die Zeilen sind passend zweifärbbar"
    if two_coloring(M.T) is not None:
        return "Transponierte der Inzidenzmatrix eines bipartiten Graphen: höchstens zwei Einsen je Zeile, die Spalten sind passend zweifärbbar"
    return None


# ----------------------------------------------------------------------------------------------- Stufe 2: ungerader Kreis

def odd_cycle_witness(M, budget: int = CYCLE_BUDGET) -> tuple[Witness | None, bool]:
    """Sucht eine k×k-Teilmatrix (k ungerade) mit genau zwei Einsen je Zeile und Spalte, die einen einzigen Kreis bilden
    (Determinante ±2). Kürzeste zuerst; Startzeile ist die kleinste Zeile des Kreises.

    Rückgabe (Zeuge oder None, vollständig durchsucht?). Kein Fund ist kein Beweis für TU."""
    m, n = M.shape
    col_rows = [frozenset(np.nonzero(M[:, j])[0].tolist()) for j in range(n)]
    row_cols = [[j for j in range(n) if M[i, j]] for i in range(m)]
    nodes = 0

    class Stop(Exception):
        pass

    def extend(rows, row_set, cols, k):
        nonlocal nodes
        nodes += 1
        if nodes > budget:
            raise Stop
        last = rows[-1]
        for j in row_cols[last]:
            if j in cols:
                continue
            hit = col_rows[j] & row_set
            if len(rows) == k:
                if hit == {rows[0], last}:
                    return rows, cols + [j]
                continue
            if hit != {last}:
                continue
            for r in sorted(col_rows[j]):
                if r <= rows[0] or r in row_set or any(r in col_rows[c] for c in cols):
                    continue
                found = extend(rows + [r], row_set | {r}, cols + [j], k)
                if found:
                    return found
        return None

    try:
        for k in range(3, min(m, n) + 1, 2):
            for r0 in range(m):
                found = extend([r0], {r0}, [], k)
                if found:
                    rows = tuple(sorted(found[0]))
                    cols = tuple(sorted(found[1]))
                    d = bareiss_det(M[np.ix_(rows, cols)])
                    assert abs(d) == 2
                    return Witness(rows, cols, d), True
    except Stop:
        return None, False
    return None, True


# ----------------------------------------------------------------------------------------------- Stufe 3: Determinanten

def count_submatrices(m: int, n: int) -> int:
    """Zahl der quadratischen Teilmatrizen ab Größe 2."""
    return sum(math.comb(m, k) * math.comb(n, k) for k in range(2, min(m, n) + 1))


def det_witness(M, budget: int | None = None, rows_only=None, chunk: int = 50_000) -> tuple[Witness | None, int, bool]:
    """Kleinste quadratische Teilmatrix mit |det| >= 2: Größe aufsteigend, dann Zeilen- und Spaltenmenge lexikografisch.

    Einträge 0, 1 oder -1 (Größe 1 ist damit erledigt). `rows_only` beschränkt die Zeilen. Rückgabe (Zeuge oder None,
    geprüfte Teilmatrizen, vollständig?)."""
    m, n = M.shape
    candidates = list(range(m)) if rows_only is None else sorted(rows_only)
    seen = 0
    A = M.astype(float)
    for k in range(2, min(len(candidates), n) + 1):
        if budget is not None and seen + math.comb(len(candidates), k) * math.comb(n, k) > budget:
            return None, seen, False
        cols = np.array(list(itertools.combinations(range(n), k)), dtype=np.intp)
        for rows in itertools.combinations(candidates, k):
            sub = A[list(rows)]
            for start in range(0, len(cols), chunk):
                part = cols[start:start + chunk]
                dets = np.linalg.det(np.moveaxis(sub[:, part], 1, 0))
                hit = np.nonzero(np.abs(dets) > 1.5)[0]
                if hit.size:
                    cs = tuple(int(v) for v in part[hit[0]])
                    d = bareiss_det(M[np.ix_(rows, cs)])
                    assert abs(d) >= 2
                    return Witness(tuple(rows), cs, d), seen + int(hit[0]) + 1, True
                seen += len(part)
    return None, seen, True


# ----------------------------------------------------------------------------------------------- Stufe 4: Ghouila-Houri

def ghouila_houri(M) -> tuple[int, ...] | None:
    """Zeilenform des Kriteriums: TU genau dann, wenn jede Zeilenmenge so mit Vorzeichen versehen werden kann, dass jede
    Spaltensumme -1, 0 oder 1 ist. Rückgabe None (TU) oder die kleinste nicht teilbare Zeilenmenge."""
    m, n = M.shape
    if m > GH_MAX:
        raise ValueError(f"mehr als {GH_MAX} Zeilen")
    vecs = np.zeros((1, n), dtype=np.int8)
    supp = np.zeros(1, dtype=np.int64)
    for i in range(m):
        row = M[i].astype(np.int8)
        vecs = np.concatenate([vecs, vecs + row, vecs - row])
        supp = np.concatenate([supp, supp | (1 << i), supp | (1 << i)])
    good = np.zeros(1 << m, dtype=bool)
    good[supp[np.all(np.abs(vecs) <= 1, axis=1)]] = True
    bad = np.nonzero(~good)[0]
    if bad.size == 0:
        return None
    best = min((bin(int(s)).count("1"), int(s)) for s in bad)[1]
    return tuple(i for i in range(m) if best >> i & 1)


def signing(M, rows) -> tuple[int, ...] | None:
    """Vorzeichen für die Zeilen `rows` mit allen Spaltensummen in {-1, 0, 1} oder None (durch Probieren, erstes Vorzeichen +1)."""
    sub = M[list(rows)]
    for rest in itertools.product((1, -1), repeat=len(rows) - 1):
        signs = (1,) + rest
        if np.all(np.abs(np.array(signs) @ sub) <= 1):
            return signs
    return None


# ----------------------------------------------------------------------------------------------- der Test

@dataclass(frozen=True)
class TUResult:
    status: str                              # "tu", "nicht_tu" oder "offen"
    method: str                              # welche Stufe entschieden hat
    reason: str
    witness: Witness | None = None           # quadratische Teilmatrix mit |det| >= 2
    bad_lines: tuple[int, ...] | None = None  # nicht teilbare Zeilen (oder Spalten) nach Ghouila-Houri
    bad_axis: str = "Zeilen"
    log: tuple[tuple[str, str], ...] = ()


def tu_test(M) -> TUResult:
    """Alle Stufen der Reihe nach; die erste, die entscheiden kann, beendet den Test."""
    M = np.asarray(M, dtype=np.int64)
    if np.any(np.abs(M) > 1):
        i, j = (int(v[0]) for v in np.nonzero(np.abs(M) > 1))
        return TUResult("nicht_tu", "Eintrag", "ein Eintrag ist größer als 1 im Betrag", Witness((i,), (j,), int(M[i, j])))
    m, n = M.shape
    zero_one = bool(np.all(M >= 0))
    log = []
    if zero_one:
        why = structure_reason(M)
        if why:
            log.append(("1. Struktur", why))
            return TUResult("tu", "Struktur", why, log=tuple(log))
        log.append(("1. Struktur", "keine Intervallmatrix und keine Inzidenzmatrix eines bipartiten Graphen erkannt"))
        cycle, complete = odd_cycle_witness(M)
        if cycle:
            k = len(cycle.rows)
            log.append(("2. ungerader Kreis", f"Zeuge der Größe {k} gefunden"))
            return TUResult("nicht_tu", "Kreissuche", f"ungerader Kreis: {k}×{k}-Teilmatrix mit Determinante {cycle.det}", cycle, log=tuple(log))
        log.append(("2. ungerader Kreis", "kein Fund" + (" (vollständig durchsucht; andere Zeugen sind möglich)" if complete else " in der Knotengrenze")))
    else:
        log.append(("1. und 2.", "die Strukturstufen gelten nur für 0/1-Matrizen und entfallen hier"))
    total = count_submatrices(m, n)
    if total <= DET_LIMIT:
        w, seen, _ = det_witness(M)
        if w:
            k = len(w.rows)
            log.append(("3. Determinanten", f"Zeuge der Größe {k} nach {seen} Teilmatrizen"))
            return TUResult("nicht_tu", "Determinanten", f"{k}×{k}-Teilmatrix mit Determinante {w.det}", w, log=tuple(log))
        log.append(("3. Determinanten", f"alle {total} quadratischen Teilmatrizen ab Größe 2 geprüft, keine mit |det| ≥ 2"))
        return TUResult("tu", "Determinanten", f"alle {total} quadratischen Teilmatrizen haben Determinante -1, 0 oder 1", log=tuple(log))
    log.append(("3. Determinanten", f"{total} Teilmatrizen sind zu viele für die vollständige Prüfung"))
    if min(m, n) <= GH_MAX:
        transposed = m > GH_MAX or n < m
        axis = "Spalten" if transposed else "Zeilen"
        bad = ghouila_houri(M.T if transposed else M)
        if bad is None:
            log.append(("4. Ghouila-Houri", f"jede Menge von {axis} lässt sich teilen"))
            return TUResult("tu", "Ghouila-Houri", f"nach Ghouila-Houri: jede Menge von {axis} lässt sich passend teilen", log=tuple(log))
        log.append(("4. Ghouila-Houri", f"nicht teilbar: {axis} {', '.join(map(str, bad))}"))
        search = M[:, list(bad)].T if transposed else M
        w, _, _ = det_witness(search, budget=RESTRICTED_BUDGET, rows_only=range(len(bad)) if transposed else bad)
        if w and transposed:
            w = Witness(tuple(w.cols), tuple(bad[i] for i in w.rows), w.det)
        return TUResult("nicht_tu", "Ghouila-Houri", f"die {axis} {', '.join(map(str, bad))} lassen sich nicht passend teilen", w,
                        bad, axis, tuple(log))
    log.append(("4. Ghouila-Houri", f"mehr als {GH_MAX} Zeilen und Spalten: zu groß"))
    return TUResult("offen", "offen", "kein Zeuge gefunden und zu groß für die vollständige Prüfung", log=tuple(log))


# ----------------------------------------------------------------------------------------------- vom Zeugen zum Bedarf

def inverse_fraction(B) -> list[list[Fraction]]:
    k = len(B)
    a = [[Fraction(int(B[i][j])) for j in range(k)] + [Fraction(int(i == j)) for j in range(k)] for i in range(k)]
    for col in range(k):
        piv = next(i for i in range(col, k) if a[i][col] != 0)
        a[col], a[piv] = a[piv], a[col]
        a[col] = [v / a[col][col] for v in a[col]]
        for i in range(k):
            if i != col and a[i][col] != 0:
                a[i] = [u - a[i][col] * v for u, v in zip(a[i], a[col])]
    return [r[k:] for r in a]


@dataclass(frozen=True)
class Construction:
    b: np.ndarray                    # Bedarf je Periode
    c: np.ndarray                    # Kosten je Schicht
    x: tuple[Fraction, ...]          # das einzige LP-Optimum (gebrochen)
    value: int                       # LP-Wert = Summe der Bedarfe in den Zeugenzeilen
    column: int                      # benutzte Spalte der inversen Teilmatrix
    rows: tuple[int, ...]
    cols: tuple[int, ...]


def witness_to_instance(M, witness: Witness) -> Construction:
    """Aus einem Zeugen B (Zeilen I, Spalten J, |det| >= 2) einer 0/1-Matrix: z = Nachkommateil der ersten gebrochenen Spalte
    von B^-1; b = B z auf I und 0 sonst; c_j = Spaltensumme über I, außerhalb von J plus 1.

    Dann ist c·x = Summe über I von (M x)_i plus Summe der x_j außerhalb von J, also mindestens die Summe der b_i, mit
    Gleichheit nur für x = z auf J und 0 sonst: genau ein LP-Optimum, und es ist gebrochen."""
    M = np.asarray(M, dtype=np.int64)
    if np.any((M != 0) & (M != 1)):
        raise ValueError("der Bau gilt nur für 0/1-Matrizen")
    rows, cols = list(witness.rows), list(witness.cols)
    B = M[np.ix_(rows, cols)]
    inv = inverse_fraction(B)
    k = len(rows)
    column = next(i for i in range(k) if any(inv[r][i].denominator != 1 for r in range(k)))
    z = [inv[r][column] - math.floor(inv[r][column]) for r in range(k)]
    bz = [sum(int(B[r][s]) * z[s] for s in range(k)) for r in range(k)]
    assert all(v.denominator == 1 and v >= 0 for v in bz)
    b = np.zeros(M.shape[0], dtype=np.int64)
    for r, v in zip(rows, bz):
        b[r] = int(v)
    c = M[rows].sum(0).astype(np.int64)
    inside = set(cols)
    for j in range(M.shape[1]):
        if j not in inside:
            c[j] += 1
    x = [Fraction(0)] * M.shape[1]
    for s, j in enumerate(cols):
        x[j] = z[s]
    return Construction(b, c, tuple(x), int(b[rows].sum()), column, tuple(rows), tuple(cols))
