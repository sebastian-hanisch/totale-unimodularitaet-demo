"""Feste Beispiele: Gegenbeispiele je Schalterstellung (Experiment 2), Matrizen des TU-Tests (Experiment 3), Spur der Rundungen."""

from dataclasses import dataclass

import numpy as np

import tum_instances as I


@dataclass(frozen=True)
class Example:
    title: str
    sets: tuple                      # Perioden je Schicht
    t: int
    costs: tuple
    demand: tuple
    exact: bool
    note: str

    def instance(self) -> I.Instance:
        return I.Instance(I.sets_matrix(self.t, self.sets), np.array(self.costs, dtype=np.int64), np.array(self.demand, dtype=np.int64), self.exact)


NESTED = Example("Ineinander liegende Blöcke, Bedarf 1", ((1,), (3, 0), (1, 2, 3), (0, 1, 2)), 4, (1, 1, 1, 1), (1, 1, 1, 1), False,
                 "Jede Schicht ist ein Block, aber es gibt keine Zeilenform. Mit der zusätzlichen Zeile „Summe der Schichten mindestens 2“ "
                 "stimmt der LP-Wert, eine gebrochene Ecke bleibt trotzdem: Diese Zeile repariert den Wert, nicht das ganze Polyeder.")
FOUR_OF_FIVE = Example("4 von 5 in Folge, ungleiche Kosten", tuple(tuple((s + i) % 5 for i in range(4)) for s in range(5)), 5,
                       (2, 3, 3, 3, 4), (2, 1, 2, 0, 2), False,
                       "Gleich lange Blöcke an jedem Start haben die Zeilenform. Die Summe der LP-Lösung ist 7/3: Abrunden auf 2 kostet 7 und ist optimal, Aufrunden auf 3 kostet 8.")
NESTED_COSTS = Example("Ineinander liegende Blöcke, ungleiche Kosten", ((1, 2, 3), (1,), (0, 1, 2), (0, 3), (0, 1, 3)), 4, (3, 2, 5, 5, 5), (2, 0, 1, 2), False,
                       "Die LP-Summe ist 5/2. Mit Summe 2 ist das LP unzulässig, mit Summe 3 bleibt nur eine gebrochene Ecke zu 25/2; das Optimum kostet 13.")
TRIANGLE_EXACT = Example("Dreierring, jede Periode genau einmal", ((0, 1), (1, 2), (0, 2)), 3, (1, 1, 1), (1, 1, 1), True,
                         "x = 1/2 je Schicht besetzt jede Periode genau einmal. Ganzzahlig geht das nicht: Jede Schicht deckt zwei Perioden, drei ist ungerade.")
TRIANGLE_EXACT_COSTS = Example("Dreierring, genau, ungleiche Kosten", ((0, 1), (1, 2), (0, 2)), 3, (1, 2, 3), (1, 1, 1), True,
                               "Das einzige LP-zulässige x ist 1/2 je Schicht, gleich welche Kosten: ganzzahlig unzulässig.")
_K4_ONE = ((0, 1, 2), (2, 3, 4), (0, 4, 5), (1, 3, 5))
SPLIT_ONE = Example("Eine geteilte Schicht (K4-Muster), Bedarf 1", _K4_ONE, 6, (1, 1, 1, 1), (1, 1, 1, 1, 1, 1), False,
                    "Drei Schichten sind ein Block, die vierte deckt die Perioden 1, 3, 5. Keine Umnummerierung macht alle vier zu Blöcken.")
SPLIT_ONE_COSTS = Example("Eine geteilte Schicht, ungleiche Kosten", _K4_ONE, 6, (2, 2, 2, 3), (1, 1, 1, 1, 1, 1), False,
                          "Dieselbe Matrix, die geteilte Schicht kostet 3 statt 2.")
SPLIT_ONE_EXACT = Example("Eine geteilte Schicht, jede Periode genau einmal", _K4_ONE, 6, (1, 1, 1, 1), (1, 1, 1, 1, 1, 1), True,
                          "x = 1/2 je Schicht besetzt jede Periode genau einmal; ganzzahlig geht das nicht.")
SPLIT_ONE_EXACT_COSTS = Example("Eine geteilte Schicht, genau, ungleiche Kosten", _K4_ONE, 6, (2, 2, 2, 3), (1, 1, 1, 1, 1, 1), True,
                                "Dieselbe Matrix mit der geteilten Schicht zu 3 statt 2.")

# (ein Block je Schicht, gleiche Kosten, exakte Besetzung) -> Beispiele
BY_SWITCH = {
    (True, True, False): (NESTED,),
    (True, False, False): (FOUR_OF_FIVE, NESTED_COSTS),
    (True, True, True): (TRIANGLE_EXACT,),
    (True, False, True): (TRIANGLE_EXACT_COSTS,),
    (False, True, False): (SPLIT_ONE,),
    (False, False, False): (SPLIT_ONE_COSTS,),
    (False, True, True): (SPLIT_ONE_EXACT,),
    (False, False, True): (SPLIT_ONE_EXACT_COSTS,),
}

# Matrizen für den TU-Test: Name -> Matrix
TU_CHOICES = {
    "5 von 7 in Folge": lambda: I.matrix_for("gleich", 7, 5),
    "3 von 7 in Folge": lambda: I.matrix_for("gleich", 7, 3),
    "2 von 4 (zyklisch)": lambda: I.matrix_for("gleich", 4, 2),
    "2 von 9 (ungerader Kreis)": lambda: I.matrix_for("gleich", 9, 2),
    "Dreierring (2 von 3)": lambda: I.matrix_for("dreierring", 3, 2),
    "K4-Muster": lambda: I.matrix_for("k4", 6, 2),
    "geteilt 2-1-2 auf 7 Perioden": lambda: I.matrix_for("geteilt", 7, 2),
    "Längen 3 und 5 ohne Umlauf (7 Perioden)": lambda: I.matrix_for("intervall", 7, 2),
    "2 von 24 (gerader Kreis)": lambda: I.matrix_for("gleich", 24, 2),
    "2 von 25 (ungerader Kreis)": lambda: I.matrix_for("gleich", 25, 2),
}
CUSTOM_MAX = 12
CUSTOM_DEFAULT = "0, 1\n1, 2\n0, 2\n2, 3"


def parse_custom(text: str, t: int) -> np.ndarray:
    """Eigene Spalten: je Zeile die Perioden einer Schicht (0 bis t-1), höchstens CUSTOM_MAX Schichten. ValueError bei Fehlern."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Bitte mindestens eine Schicht eingeben")
    if len(lines) > CUSTOM_MAX:
        raise ValueError(f"höchstens {CUSTOM_MAX} Schichten (Zeilen)")
    sets = []
    for number, ln in enumerate(lines, 1):
        tokens = [tok for tok in ln.replace(";", ",").replace(" ", ",").split(",") if tok]
        try:
            members = {int(tok) for tok in tokens}
        except ValueError as exc:
            raise ValueError(f"Zeile {number}: nur ganze Zahlen") from exc
        if not members or min(members) < 0 or max(members) >= t:
            raise ValueError(f"Zeile {number}: Perioden von 0 bis {t - 1}")
        sets.append(tuple(sorted(members)))
    return I.sets_matrix(t, sets)


# König-Reiter: Viereck und Dreieck mit festen Knotenlagen
SQUARE_EDGES = ((0, 1), (1, 2), (2, 3), (0, 3))
TRIANGLE_EDGES = ((0, 1), (1, 2), (0, 2))


def incidence(n: int, edges) -> np.ndarray:
    M = np.zeros((n, len(edges)), dtype=np.int64)
    for j, (u, v) in enumerate(edges):
        M[u, j] = M[v, j] = 1
    return M
