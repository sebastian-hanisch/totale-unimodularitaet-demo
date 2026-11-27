"""Zweiter Löser für das ganzzahlige Optimum: CP-SAT aus OR-Tools, ganzzahlig, ohne Gleitkomma. Nur für Werkzeuge und Tests (nicht in der App).

`tum_make_tables.py --check --zweitloeser` rechnet die eingefrorenen Tabellen mit diesem Löser statt mit scipy.optimize.milp nach."""

import numpy as np
from ortools.sat.python import cp_model

import tum_core


def loese(M, c, b, exact: bool = False, upper=None, time_limit: float = 60.0):
    """Wie tum_core.solve_ip, aber mit CP-SAT: min c·x, M x >= b (oder = b), 0 <= x <= upper, x ganzzahlig."""
    M = np.asarray(M, np.int64)
    n = M.shape[1]
    schranke = int(np.abs(np.asarray(b, np.int64)).sum()) + 5        # größere Werte einer Schicht helfen bei den Kosten c >= 0 nicht
    modell = cp_model.CpModel()
    x = [modell.NewIntVar(0, schranke if upper is None or upper[j] is None else int(upper[j]), f"x{j}") for j in range(n)]
    for zeile, bi in zip(M, b):
        summe = sum(int(a) * x[j] for j, a in enumerate(zeile) if a)
        modell.Add(summe == int(bi)) if exact else modell.Add(summe >= int(bi))
    modell.Minimize(sum(int(c[j]) * x[j] for j in range(n)))
    loeser = cp_model.CpSolver()
    loeser.parameters.max_time_in_seconds = time_limit
    loeser.parameters.num_workers = 1
    status = loeser.Solve(modell)
    if status == cp_model.INFEASIBLE:
        return tum_core.IPResult("unzulaessig")
    if status != cp_model.OPTIMAL:
        return tum_core.IPResult("nicht bestimmt")
    werte = np.array([loeser.Value(v) for v in x], np.int64)
    return tum_core.IPResult("optimal", int(np.dot(c, werte)), werte)
