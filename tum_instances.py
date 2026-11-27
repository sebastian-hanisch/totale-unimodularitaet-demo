"""Instanzen: Schichtmatrizen, Kosten und Bedarf (alle ausgedacht).

Konvention: M[p][j] = 1, wenn Schicht j die Periode p deckt (Zeilen = Perioden, Spalten = Schichten); Perioden und Schichten zählen ab 0.
Zufall nur über SplitMix64 aus tum_rng; Ziehreihenfolge: bei Zufallsblöcken erst die Matrix (mit Kosten), sonst erst die zufälligen Kosten,
danach der Bedarf aus demselben Strom."""

from dataclasses import dataclass

import numpy as np

import tum_rng

SPLIT_PATTERN = (1, 1, 0, 1, 1)                       # zwei Perioden an, eine Pause, zwei an
K4_SETS = ((3, 4, 5), (1, 2, 3), (0, 2, 5), (0, 1, 4))      # jede Periode in genau zwei Schichten, je zwei Schichten teilen genau eine
K4_ONE_SPLIT_SETS = ((0, 1, 2), (2, 3, 4), (0, 4, 5), (1, 3, 5))   # dieselbe Struktur, nur die letzte Schicht ist geteilt
DEMAND_MAX = 10
RANDOM_COST_MAX = 9
HAND_DEMAND_MAX = 50
HAND_COST_MIN, HAND_COST_MAX = 1, 99

FAMILIES = ("gleich", "zwei", "intervall", "zufall", "geteilt", "dreierring", "k4", "k4eins")
FIXED_FAMILIES = {"dreierring": 3, "k4": 6, "k4eins": 6}   # Familien mit fester Periodenzahl


def block(k: int) -> tuple[int, ...]:
    return (1,) * k


def pattern_matrix(t: int, patterns, cyclic: bool = True) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Je Muster (0/1-Folge ab der Startperiode) alle Startperioden. Rückgabe (M, [(Musterindex, Start)] je Spalte).

    Mit cyclic=False nur Starts, bei denen das Muster nicht über das Periodenende hinausläuft."""
    cols, info = [], []
    for p, pat in enumerate(patterns):
        starts = range(t) if cyclic else range(t - len(pat) + 1)
        for s in starts:
            col = np.zeros(t, dtype=np.int64)
            for i, bit in enumerate(pat):
                if bit:
                    col[(s + i) % t] = 1
            cols.append(col)
            info.append((p, s))
    return np.array(cols, dtype=np.int64).T, info


def sets_matrix(t: int, sets) -> np.ndarray:
    """Matrix aus Periodenmengen (je Menge eine Spalte)."""
    M = np.zeros((t, len(sets)), dtype=np.int64)
    for j, members in enumerate(sets):
        for p in members:
            M[p, j] = 1
    return M


def random_blocks(rng, t: int, m: int, max_cost: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """m zufällige zyklische Blöcke (Start gleichverteilt, Länge 1 bis t-1) mit Kosten 1 bis max_cost.

    Deckt der Satz eine Periode nicht, wird er samt Kosten neu gezogen."""
    while True:
        M = np.zeros((t, m), dtype=np.int64)
        for j in range(m):
            s, length = rng.below(t), 1 + rng.below(t - 1)
            for i in range(length):
                M[(s + i) % t, j] = 1
        c = np.array([1 + rng.below(max_cost) for _ in range(m)], dtype=np.int64)
        if M.sum(1).min() > 0:
            return M, c


def draw_demand(rng, t: int, dmax: int = DEMAND_MAX) -> np.ndarray:
    return np.array([rng.below(dmax + 1) for _ in range(t)], dtype=np.int64)


def matrix_for(family: str, t: int, k: int) -> np.ndarray:
    """Die Matrix der Familien mit festen Mustern (ohne Zufallsblöcke)."""
    if family == "gleich":
        return pattern_matrix(t, [block(k)])[0]
    if family == "zwei":
        return pattern_matrix(t, [block(3), block(5)])[0]
    if family == "intervall":
        return pattern_matrix(t, [block(3), block(5)], cyclic=False)[0]
    if family == "geteilt":
        return pattern_matrix(t, [SPLIT_PATTERN])[0]
    if family == "dreierring":
        return pattern_matrix(3, [block(2)])[0]
    if family == "k4":
        return sets_matrix(6, K4_SETS)
    if family == "k4eins":
        return sets_matrix(6, K4_ONE_SPLIT_SETS)
    raise ValueError(f"Familie ohne feste Matrix: {family}")


def length_costs(M: np.ndarray) -> np.ndarray:
    """Kosten nach Länge: Schichten mit höchstens 3 Perioden kosten 3, längere 4."""
    return np.where(M.sum(0) <= 3, 3, 4).astype(np.int64)


def parse_vector(text: str, length: int, lo: int, hi: int, fill: int = 1) -> tuple[np.ndarray, str | None]:
    """Ganzzahlen, durch Komma, Semikolon oder Leerzeichen getrennt. Fehlende Werte werden mit `fill` ergänzt, überzählige ignoriert.

    ValueError bei Nicht-Zahlen oder Werten außerhalb von lo bis hi."""
    tokens = [tok for tok in text.replace(";", ",").replace(" ", ",").split(",") if tok]
    values = []
    for tok in tokens:
        try:
            v = int(tok)
        except ValueError as exc:
            raise ValueError(f"„{tok}“ ist keine ganze Zahl") from exc
        if not lo <= v <= hi:
            raise ValueError(f"{v} liegt außerhalb von {lo} bis {hi}")
        values.append(v)
    note = None
    if len(values) < length:
        note = f"{len(values)} Werte angegeben, gebraucht werden {length}: Die übrigen sind mit {fill} ergänzt."
    elif len(values) > length:
        note = f"{len(values)} Werte angegeben, gebraucht werden {length}: Die überzähligen sind ignoriert."
    values = (values + [fill] * length)[:length]
    return np.array(values, dtype=np.int64), note


@dataclass(frozen=True)
class Instance:
    M: np.ndarray
    c: np.ndarray
    b: np.ndarray
    exact: bool = False
    notes: tuple[str, ...] = ()

    @property
    def t(self) -> int:
        return self.M.shape[0]

    @property
    def n(self) -> int:
        return self.M.shape[1]


def make_instance(family: str, t: int, k: int, m: int, cost_mode: str, demand_mode: str, seed: int,
                  cost_text: str = "", demand_text: str = "", exact: bool = False) -> Instance:
    """Instanz aus den Einstellungen. Ungültige Handeingaben werden durch lauter Einsen ersetzt und als Hinweis gemeldet."""
    rng = tum_rng.SplitMix64(seed)
    notes = []
    t = FIXED_FAMILIES.get(family, t)
    if family == "zufall":
        M, drawn = random_blocks(rng, t, m, RANDOM_COST_MAX if cost_mode == "zufall" else 1)
        c = drawn
    else:
        M = matrix_for(family, t, min(k, t - 1))
        c = np.ones(M.shape[1], dtype=np.int64)
        if cost_mode == "zufall":
            c = np.array([1 + rng.below(RANDOM_COST_MAX) for _ in range(M.shape[1])], dtype=np.int64)
        elif cost_mode == "laenge":
            c = length_costs(M)
    if cost_mode == "hand":
        try:
            c, note = parse_vector(cost_text, M.shape[1], HAND_COST_MIN, HAND_COST_MAX)
            if note:
                notes.append("Kosten: " + note)
        except ValueError as exc:
            c = np.ones(M.shape[1], dtype=np.int64)
            notes.append(f"Kosten nicht lesbar ({exc}); gerechnet wird mit Kosten 1 je Schicht.")
    if demand_mode == "zufall":
        b = draw_demand(rng, t)
    elif demand_mode == "eins":
        b = np.ones(t, dtype=np.int64)
    else:
        try:
            b, note = parse_vector(demand_text, t, 0, HAND_DEMAND_MAX)
            if note:
                notes.append("Bedarf: " + note)
        except ValueError as exc:
            b = np.ones(t, dtype=np.int64)
            notes.append(f"Bedarf nicht lesbar ({exc}); gerechnet wird mit Bedarf 1 je Periode.")
    return Instance(M, c, b, exact, tuple(notes))


def shift_label(M: np.ndarray, j: int) -> str:
    """Schichtname mit den gedeckten Perioden, bei einem zyklischen Block in Laufrichtung (z. B. „S5: 5, 6, 0“)."""
    members = [int(p) for p in np.nonzero(M[:, j])[0]]
    t = M.shape[0]
    starts = [p for p in members if not M[(p - 1) % t, j]]
    if len(starts) == 1:
        members = [(starts[0] + i) % t for i in range(len(members))]
    return f"S{j}: " + ", ".join(str(p) for p in members)


def network_matrix(parent: list, down: list, arcs: list) -> np.ndarray:
    """Netzwerkmatrix: Zeilen = Baumbögen (Knoten v >= 1 hängt an parent[v]; down[v] = True: Bogen zeigt vom Elternknoten zu v),
    Spalten = Bögen (u, w). Eintrag +1 / -1, wenn der Baumweg von u nach w den Baumbogen vorwärts / rückwärts durchläuft, sonst 0."""
    def path_to_root(v):
        path = [v]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])
        return path

    M = np.zeros((len(parent) - 1, len(arcs)), dtype=np.int64)
    for j, (u, w) in enumerate(arcs):
        pu, pw = path_to_root(u), path_to_root(w)
        common = next(a for a in pu if a in pw)
        for a in pu[:pu.index(common)]:          # aufwärts: vom Kind a zum Elternknoten
            M[a - 1, j] = -1 if down[a] else 1
        for a in pw[:pw.index(common)]:          # abwärts: vom Elternknoten zum Kind a
            M[a - 1, j] = 1 if down[a] else -1
    return M


def random_tree_arcs(rng, n_nodes: int, n_arcs: int) -> tuple[list, list, list]:
    """Zufallsbaum (Knoten v hängt an einem Knoten < v, Richtung zufällig) und n_arcs Bögen zwischen verschiedenen Knoten."""
    parent = [None] + [rng.below(v) for v in range(1, n_nodes)]
    down = [None] + [bool(rng.below(2)) for _ in range(1, n_nodes)]
    arcs = []
    for _ in range(n_arcs):
        u = rng.below(n_nodes)
        w = (u + 1 + rng.below(n_nodes - 1)) % n_nodes
        arcs.append((u, w))
    return parent, down, arcs
