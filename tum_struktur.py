"""Struktur der Schichtmatrix: zusammenhängende Blöcke (nach passendem Umnummerieren) und das Verfahren aus dem Beweis.

Spaltenform: Es gibt eine zyklische Reihenfolge der Perioden, in der jede Schicht ein zusammenhängender Block ist.
Zeilenform: Es gibt eine zyklische Reihenfolge der Schichten, in der für jede Periode die deckenden Schichten zusammenhängen.

Entschieden wird die Reihenfolge durch eine Tiefensuche mit gemerkten Sackgassen: Eine Teilfolge lässt sich nur fortsetzen, wenn die nächste
Spalte in allen angefangenen, noch unvollständigen Zeilen liegt; ob das Fortsetzen gelingt, hängt nur von der Menge der schon gesetzten
Spalten ab. Für zyklische Reihenfolgen werden vorher alle Zeilen, die eine feste Spalte enthalten, durch ihr Komplement ersetzt (das
Komplement eines zyklischen Blocks ist wieder einer); dann genügt die lineare Reihenfolge. Die Suche hat eine Knotengrenze."""

import math
from dataclasses import dataclass

import numpy as np

import tum_core

SEARCH_BUDGET = 200_000


class _Budget(Exception):
    pass


def is_cyclic_block(column) -> bool:
    """Höchstens ein Blockanfang auf dem Kreis (eine leere oder volle Spalte zählt als Block)."""
    col = [int(v) for v in column]
    return sum(1 for p in range(len(col)) if col[p] and not col[p - 1]) <= 1


def is_linear_block(column) -> bool:
    """Die Einsen hängen ohne Umlauf zusammen."""
    ones = [p for p, v in enumerate(column) if v]
    return not ones or ones[-1] - ones[0] + 1 == len(ones)


def block_start(column) -> int:
    """Anfang eines zyklischen Blocks (0 bei leerer oder voller Spalte)."""
    col = [int(v) for v in column]
    starts = [p for p in range(len(col)) if col[p] and not col[p - 1]]
    return starts[0] if starts else 0


def check_order(M, order, cyclic: bool) -> bool:
    """Unabhängiger Prüfer: Bilden in jeder Zeile die Einsen in dieser Spaltenfolge einen (zyklischen) Block?"""
    for row in M:
        r = [int(row[j]) for j in order]
        if not (is_cyclic_block(r) if cyclic else is_linear_block(r)):
            return False
    return True


def _linear_search(masks: list[int], n: int, budget: int) -> list[int] | None:
    """Reihenfolge der Spalten 0..n-1, in der jede Zeile (Bitmaske) zusammenhängt, oder None. _Budget bei Überschreitung."""
    full = (1 << n) - 1
    masks = [m for m in set(masks) if m & (m - 1) and m != full]   # Zeilen mit einer Eins oder allen Einsen sind immer Blöcke
    dead: set[int] = set()
    order: list[int] = []
    nodes = 0

    def extend(placed: int) -> bool:
        nonlocal nodes
        if placed == full:
            return True
        if placed in dead:
            return False
        nodes += 1
        if nodes > budget:
            raise _Budget
        allowed = full & ~placed
        for m in masks:
            if m & placed and m & ~placed:        # angefangen und unvollständig: die nächste Spalte muss dazugehören
                allowed &= m
        while allowed:
            bit = allowed & -allowed
            allowed ^= bit
            order.append(bit.bit_length() - 1)
            if extend(placed | bit):
                return True
            order.pop()
        dead.add(placed)
        return False

    return order if extend(0) else None


def row_order(M, cyclic: bool = True, budget: int = SEARCH_BUDGET) -> tuple[list[int] | None, bool]:
    """Spaltenreihenfolge, in der jede Zeile ein Block ist. Rückgabe (Reihenfolge oder None, entschieden?).

    (None, True) heißt: es gibt keine; (None, False): die Knotengrenze ist erreicht, nicht bestimmt."""
    M = np.asarray(M)
    if np.any((M != 0) & (M != 1)):
        raise ValueError("nur 0/1-Matrizen")
    n = M.shape[1]
    groups: dict[bytes, list[int]] = {}                       # gleiche Spalten dürfen nebeneinander stehen
    for j in range(n):
        groups.setdefault(M[:, j].tobytes(), []).append(j)
    reps = [g[0] for g in groups.values()]
    R = M[:, reps]
    masks = [sum(1 << j for j in range(len(reps)) if R[i, j]) for i in range(R.shape[0])]
    if cyclic and reps:
        full = (1 << len(reps)) - 1
        masks = [m ^ full if m & 1 else m for m in masks]     # Komplement aller Zeilen, die Spalte 0 enthalten
    try:
        found = _linear_search(masks, len(reps), budget)
    except (_Budget, RecursionError):
        return None, False
    if found is None:
        return None, True
    order = [j for r in found for j in groups[M[:, reps[r]].tobytes()]]
    assert check_order(M, order, cyclic)
    return order, True


def column_order(M, cyclic: bool = True, budget: int = SEARCH_BUDGET) -> tuple[list[int] | None, bool]:
    """Periodenreihenfolge, in der jede Schicht ein Block ist (die Zeilenform der transponierten Matrix)."""
    return row_order(np.asarray(M).T, cyclic, budget)


def has_nested(M) -> bool:
    """Liegt die Periodenmenge einer Schicht echt in der einer anderen?"""
    sets = [frozenset(np.nonzero(M[:, j])[0].tolist()) for j in range(M.shape[1])]
    return any(a < b for a in sets for b in sets)


def multiplier_relabel(t: int, a: int) -> list[int]:
    """Neue Periodennummern: Periode p bekommt die Nummer a·p mod t (nur für a teilerfremd zu t eine Umnummerierung)."""
    if math.gcd(a, t) != 1:
        raise ValueError(f"{a} ist nicht teilerfremd zu {t}")
    return [(a * p) % t for p in range(t)]


def relabel_rows(M, new_numbers: list[int]) -> np.ndarray:
    """Matrix mit umnummerierten Perioden."""
    out = np.zeros_like(M)
    for p, q in enumerate(new_numbers):
        out[q] = M[p]
    return out


# ----------------------------------------------------------------------------------------------- Verfahren aus dem Beweis

def merge_equal_columns(M, upper=None) -> tuple[np.ndarray, list[list[int]], list]:
    """Schritt 1a: gleiche Spalten zusammenlegen, Obergrenzen addieren. Rückgabe (Matrix, Gruppen, Obergrenzen je Gruppe)."""
    groups: dict[bytes, list[int]] = {}
    for j in range(M.shape[1]):
        groups.setdefault(M[:, j].tobytes(), []).append(j)
    members = list(groups.values())
    bounds = [None if upper is None or any(upper[j] is None for j in g) else sum(upper[j] for j in g) for g in members]
    return M[:, [g[0] for g in members]], members, bounds


def prefer_long(A, b, z: float, upper) -> np.ndarray:
    """Schritt 1b: unter den LP-Optima (Summe x = z) eines mit möglichst großer Summe x_j · Länge_j."""
    from scipy.optimize import linprog

    n = A.shape[1]
    length = A.sum(0).astype(float)
    r = linprog(-length, A_ub=np.vstack([-A, np.ones(n)]), b_ub=np.concatenate([-np.asarray(b, float), [z + 1e-9]]),
                bounds=[(0, u) for u in upper], method="highs-ds")
    if r.status != 0:
        raise RuntimeError(f"zweites LP nicht gelöst: {r.message}")
    return r.x


def fractional_columns(x) -> list[int]:
    return [j for j, v in enumerate(x) if abs(v - round(v)) > tum_core.TOL]


@dataclass(frozen=True)
class ProofSteps:
    z: float                              # LP-Wert (Zahl der Schichten)
    merged: np.ndarray                    # Matrix nach dem Zusammenlegen gleicher Spalten
    x_long: np.ndarray                    # Optimum mit bevorzugt langen Schichten
    fractional: tuple[int, ...]           # Spalten mit gebrochenem Wert, in der Reihenfolge ihrer Blockanfänge
    nested_fraction: bool                 # liegt eine gebrochene Schicht echt in einer anderen gebrochenen? (laut Beweis nie)
    row_form: bool                        # Zeilenform der gebrochenen Spalten in der Startreihenfolge (laut Beweis immer)
    rest_demand: np.ndarray
    target: int                           # festgesetzte Summe der gebrochenen Spalten
    rest_integral: bool                   # ist die Ecke des Restproblems ganzzahlig? (laut Beweis immer)
    solution: np.ndarray                  # ganzzahlige Lösung zur ursprünglichen Matrix


def solve_by_proof(M, b, period_order: list[int], upper=None) -> ProofSteps | None:
    """Die Schritte des Beweises als Verfahren (Kosten 1 je Schicht, M x >= b): liefert eine ganzzahlige Lösung mit
    aufgerundet-LP-vielen Schichten. `period_order` ist eine Periodenfolge, in der jede Schicht ein zyklischer Block ist.
    None, wenn schon das LP unzulässig ist."""
    P = M[period_order]                                      # Perioden so anordnen, dass jede Schicht ein Block ist
    bb = np.asarray(b)[period_order]
    if not all(is_cyclic_block(P[:, j]) for j in range(P.shape[1])):
        raise ValueError("in dieser Periodenfolge ist nicht jede Schicht ein Block")
    A, members, bounds = merge_equal_columns(P, upper)
    first = tum_core.solve_lp(A, np.ones(A.shape[1]), bb, upper=bounds)
    if first is None:
        return None
    x = prefer_long(A, bb, first.value, bounds)
    frac = sorted(fractional_columns(x), key=lambda j: (block_start(A[:, j]), j))
    sets = {j: frozenset(np.nonzero(A[:, j])[0].tolist()) for j in frac}
    nested_fraction = any(sets[a] < sets[d] for a in frac for d in frac)
    form = check_order(A, frac, True) if frac else True
    whole = np.array([0 if j in sets else int(round(x[j])) for j in range(A.shape[1])], dtype=np.int64)
    rest = np.maximum(bb - A @ whole, 0)
    result = whole.copy()
    target, integral = 0, True
    if frac:
        target = math.ceil(float(sum(x[j] for j in frac)) - tum_core.TOL)
        sub = tum_core.solve_lp(A[:, frac], np.ones(len(frac)), rest, total=target, upper=[bounds[j] for j in frac])
        if sub is None:
            raise RuntimeError("Restproblem unzulässig, das widerspricht dem Beweis")
        integral = tum_core.is_integral(sub.x)
        for pos, j in enumerate(frac):
            result[j] = int(round(sub.x[pos]))
    solution = np.zeros(M.shape[1], dtype=np.int64)
    for g, group in enumerate(members):
        left = int(result[g])
        for j in group:                                      # auf die ursprünglichen Spalten zurückverteilen
            cap = left if upper is None or upper[j] is None else min(left, upper[j])
            solution[j] = cap
            left -= cap
    return ProofSteps(first.value, A, x, tuple(frac), nested_fraction, form, rest, target, integral, solution)


def one_sum_shortcut(M, b, x_lp) -> bool:
    """Die Abkürzung ohne die Schritte des Beweises: nur die Summe der ersten LP-Ecke aufrunden und neu lösen.
    Rückgabe: ist die neue Ecke ganzzahlig?"""
    total = math.ceil(float(np.sum(x_lp)) - tum_core.TOL)
    sub = tum_core.solve_lp(M, np.ones(M.shape[1]), b, total=total)
    if sub is None:
        raise RuntimeError("bei >= ist die aufgerundete Summe immer zulässig")
    return tum_core.is_integral(sub.x)
