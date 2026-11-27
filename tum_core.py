"""LP, ganzzahlige Referenz und die Rundungsarten.

Alle Aufgaben: min c·x, M x >= b (exact: M x = b), x >= 0. LP mit HiGHS (dualer Simplex, liefert Ecken), ganzzahlig mit HiGHS-MILP
(Lücke 0, mit Zeitgrenze). Bei mehreren Optima hängt die gelieferte Ecke vom Löser ab."""

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

TOL = 1e-6                    # ab diesem Abstand zur nächsten ganzen Zahl gilt ein Wert als gebrochen
IP_TIME_LIMIT = 5.0           # Sekunden je ganzzahliger Rechnung; danach "nicht bestimmt"


@dataclass(frozen=True)
class LPResult:
    value: float
    x: np.ndarray
    dual: np.ndarray | None = None      # Dualpreise der Deckungszeilen (bei >= nichtnegativ)


@dataclass(frozen=True)
class IPResult:
    status: str                          # "optimal", "unzulaessig" oder "nicht bestimmt"
    value: int | None = None
    x: np.ndarray | None = None


def is_integral(x) -> bool:
    x = np.asarray(x, float)
    return bool(np.all(np.abs(x - np.round(x)) <= TOL))


def check_cover(M, b, x, exact: bool = False) -> bool:
    """Unabhängiger Zulässigkeitsprüfer: x >= 0 und M x >= b (exact: M x = b)."""
    x = np.asarray(x, float)
    if np.any(x < -TOL):
        return False
    cover = M @ x
    if exact:
        return bool(np.all(np.abs(cover - b) <= 1e-6))
    return bool(np.all(cover >= b - 1e-6))


def solve_lp(M, c, b, total=None, exact: bool = False, upper=None) -> LPResult | None:
    """LP-Relaxierung, wahlweise mit fester Summe sum(x) = total und Obergrenzen (None = keine). None, wenn unzulässig."""
    n = M.shape[1]
    eq_rows, eq_rhs = [], []
    if exact:
        eq_rows += [row for row in M]
        eq_rhs += [float(v) for v in b]
    if total is not None:
        eq_rows.append(np.ones(n))
        eq_rhs.append(float(total))
    bounds = [(0, None)] * n if upper is None else [(0, u) for u in upper]
    r = linprog(c, A_ub=None if exact else -M, b_ub=None if exact else -np.asarray(b, float),
                A_eq=np.array(eq_rows) if eq_rows else None, b_eq=np.array(eq_rhs) if eq_rhs else None,
                bounds=bounds, method="highs-ds")
    if r.status == 2:
        return None
    if r.status != 0:
        raise RuntimeError(f"LP nicht gelöst: {r.message}")
    marg = r.eqlin.marginals[:M.shape[0]] if exact else -r.ineqlin.marginals
    return LPResult(float(r.fun), np.asarray(r.x, float), np.asarray(marg, float))


def solve_ip(M, c, b, exact: bool = False, upper=None, time_limit: float = IP_TIME_LIMIT) -> IPResult:
    """Ganzzahliges Optimum; die Lösung wird ganzzahlig nachgeprüft. Zeitgrenze erreicht: "nicht bestimmt"."""
    n = M.shape[1]
    ub = np.inf if upper is None else np.array([np.inf if u is None else u for u in upper], float)
    r = milp(np.asarray(c, float), constraints=LinearConstraint(M, b, b if exact else np.inf), integrality=np.ones(n),
             bounds=Bounds(0, ub), options={"mip_rel_gap": 0.0, "time_limit": time_limit})
    if r.status == 2:
        return IPResult("unzulaessig")
    if r.status != 0:
        return IPResult("nicht bestimmt")
    x = np.round(r.x).astype(np.int64)
    if not check_cover(M, b, x, exact):
        return IPResult("nicht bestimmt")
    return IPResult("optimal", int(np.dot(c, x)), x)


def check_against(ip: IPResult, M, c, b, exact: bool, lp_value: float, candidates) -> IPResult:
    """Gegenprobe zur Antwort des MILP mit dem, was die Demo ohnehin weiß: Kein ganzzahliger Wert liegt unter dem LP-Wert, keine eigene zulässige
    ganzzahlige Lösung ist billiger als das Optimum, und gibt es eine, ist die Aufgabe nicht unzulässig. Bei einem Widerspruch: „nicht bestimmt“.
    Ein Beweis der Optimalität ist das nicht: Ein falscher Wert, den keine eigene Lösung unterbietet, bleibt unentdeckt."""
    costs = [int(np.dot(c, x)) for x in candidates if x is not None and check_cover(M, b, x, exact)]
    if ip.status == "optimal" and (ip.value < lp_value - 1e-6 or (costs and min(costs) < ip.value)):
        return IPResult("nicht bestimmt")
    if ip.status == "unzulaessig" and costs:
        return IPResult("nicht bestimmt")
    return ip


# ----------------------------------------------------------------------------------------------- exakte Nachprüfung

def rationalize(values, max_den: int = 1000) -> list[Fraction]:
    return [Fraction(float(v)).limit_denominator(max_den) for v in values]


def exact_certificate(M, c, b, lp: LPResult, exact: bool = False):
    """Prüft die Brüche zur LP-Lösung mit Primal- und Dualpunkt in exakter Rechnung (schwache Dualität).

    Rückgabe (x als Brüche, Wert) bei gelungenem Nachweis der Optimalität, sonst None."""
    if lp is None or lp.dual is None:
        return None
    x = rationalize(lp.x)
    y = rationalize(lp.dual)
    rows = [[int(v) for v in row] for row in M]
    if any(v < 0 for v in x) or (not exact and any(v < 0 for v in y)):
        return None
    for row, bi in zip(rows, b):
        cover = sum((a * x[j] for j, a in enumerate(row) if a), Fraction(0))
        if (cover != int(bi)) if exact else (cover < int(bi)):
            return None
    for j in range(M.shape[1]):
        if sum(y[i] * rows[i][j] for i in range(M.shape[0])) > int(c[j]):
            return None
    primal = sum(int(c[j]) * x[j] for j in range(M.shape[1]))
    dual = sum(y[i] * int(b[i]) for i in range(M.shape[0]))
    return (x, primal) if primal == dual else None


# ----------------------------------------------------------------------------------------------- 1. Wert runden

def round_value(z: float, unit: int = 1) -> int:
    """Den LP-Wert auf das nächste Vielfache der Kosteneinheit aufrunden (bei Kosten 1 je Schicht: aufrunden)."""
    return unit * math.ceil(z / unit - TOL)


# ----------------------------------------------------------------------------------------------- 2. Summe runden

@dataclass(frozen=True)
class Branch:
    total: int
    value: float | None                   # None: mit dieser Summe unzulässig
    x: np.ndarray | None
    integral: bool


def sum_targets(x_lp) -> list[int]:
    """Die Summe T* der LP-Lösung abgerundet und aufgerundet (bei ganzzahligem T* nur ein Wert)."""
    s = float(np.sum(x_lp))
    return sorted({math.floor(s + TOL), math.ceil(s - TOL)})


def sum_branches(M, c, b, x_lp, exact: bool = False) -> list[Branch]:
    """Je Zielsumme ein LP mit sum(x) = T."""
    out = []
    for total in sum_targets(x_lp):
        r = solve_lp(M, c, b, total=total, exact=exact)
        if r is None:
            out.append(Branch(total, None, None, False))
        else:
            out.append(Branch(total, r.value, r.x, is_integral(r.x)))
    return out


@dataclass(frozen=True)
class SumRule:
    bound: float | None                   # kleinster zulässiger Zweigwert: untere Schranke für jede ganzzahlige Lösung
    solution: np.ndarray | None           # ganzzahlige Lösung mit dem Wert der Schranke, also bewiesen optimal
    other: np.ndarray | None = None       # ganzzahlige Lösung eines teureren Zweiges (ohne Optimalitätsaussage)


def choose_branch(branches: list[Branch]) -> SumRule:
    """Der billigste zulässige Zweig gibt die Schranke; bei Gleichstand gewinnt ein ganzzahliger Zweig (dann der mit kleinerer Summe)."""
    feasible = [br for br in branches if br.value is not None]
    if not feasible:
        return SumRule(None, None)
    bound = min(br.value for br in feasible)
    at_min = [br for br in feasible if br.value <= bound + 1e-7 and br.integral]
    solution = np.round(at_min[0].x).astype(np.int64) if at_min else None
    others = [br for br in feasible if br.integral and br.value > bound + 1e-7]
    other = np.round(min(others, key=lambda br: br.value).x).astype(np.int64) if others and solution is None else None
    return SumRule(bound, solution, other)


# ----------------------------------------------------------------------------------------------- 3. Lösung runden

def ceil_solution(x) -> np.ndarray:
    """Jede Komponente aufrunden (bei >= immer zulässig)."""
    return np.ceil(np.asarray(x, float) - TOL).astype(np.int64)


def prune_cover(M, c, b, x) -> np.ndarray:
    """Überzählige Schichten streichen: teuerste zuerst (bei Gleichstand die kleinste Nummer), je Schicht so oft, wie die Deckung hält."""
    x = np.array(x, dtype=np.int64)
    cover = M @ x
    for j in sorted(range(len(x)), key=lambda j: (-int(c[j]), j)):
        while x[j] > 0 and np.all(cover - M[:, j] >= b):
            x[j] -= 1
            cover = cover - M[:, j]
    return x


# ----------------------------------------------------------------------------------------------- Vergleich einer Instanz

@dataclass(frozen=True)
class Rounding:
    lp: LPResult | None
    ip: IPResult
    unit: int                             # Kosteneinheit der Wert-Rundung (gemeinsamer Kostensatz oder 1)
    value_rounded: int | None
    branches: tuple[Branch, ...]
    sum_rule: SumRule
    ceiled: np.ndarray | None             # nur bei >=
    pruned: np.ndarray | None             # nur bei >=


def common_cost(c) -> int:
    """Kosten aller Schichten, wenn sie gleich sind, sonst 1."""
    values = {int(v) for v in c}
    return values.pop() if len(values) == 1 else 1


def compare_roundings(M, c, b, exact: bool = False) -> Rounding:
    """Alle Rundungen an derselben Instanz, dazu das ganzzahlige Optimum. Die Rundungen werden auch bei ganzzahliger LP-Ecke berechnet."""
    lp = solve_lp(M, c, b, exact=exact)
    unit = common_cost(c)
    if lp is None:
        return Rounding(None, IPResult("unzulaessig"), unit, None, (), SumRule(None, None), None, None)
    ip = solve_ip(M, c, b, exact=exact)
    branches = tuple(sum_branches(M, c, b, lp.x, exact))
    ceiled = pruned = None
    if not exact:
        ceiled = ceil_solution(lp.x)
        pruned = prune_cover(M, c, b, ceiled)
    rule = choose_branch(list(branches))
    ip = check_against(ip, M, c, b, exact, lp.value, (rule.solution, rule.other, ceiled, pruned))
    return Rounding(lp, ip, unit, round_value(lp.value, unit), branches, rule, ceiled, pruned)
