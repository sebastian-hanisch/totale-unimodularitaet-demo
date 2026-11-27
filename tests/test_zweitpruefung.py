"""Absicherung des ganzzahligen Optimums: (1) die Gegenprobe der App gegen eine falsche Löserantwort, mit Ersatzlösern; (2) ein zweiter Löser (CP-SAT)
für eingefrorene Zahlen und Zufallsinstanzen. Die vollständige Nachrechnung aller Tabellen: `python tools/tum_make_tables.py --check --zweitloeser`."""

import sys
from pathlib import Path

import numpy as np
import pytest

import tum_core
import tum_instances as I
import tum_rng

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

M1, c1, b1 = np.array([[1]]), np.array([1]), np.array([2])      # eine Periode, eine Schicht, Bedarf 2: das Optimum ist 2


class _Antwort:
    def __init__(self, status, x=None):
        self.status, self.x, self.message = status, x, "Ersatzlöser"


def test_ein_zu_schlechtes_optimum_mit_status_0_wird_nicht_als_optimal_gezeigt(monkeypatch):
    """Der Ersatzlöser meldet 3 als optimal, obwohl die eigene Rundung der App eine Lösung für 2 liefert."""
    monkeypatch.setattr(tum_core, "milp", lambda *a, **kw: _Antwort(0, np.array([3.0])))
    assert tum_core.compare_roundings(M1, c1, b1).ip.status == "nicht bestimmt"


def test_unzulaessig_trotz_eigener_ganzzahliger_loesung_wird_nicht_gezeigt(monkeypatch):
    monkeypatch.setattr(tum_core, "milp", lambda *a, **kw: _Antwort(2))
    assert tum_core.compare_roundings(M1, c1, b1).ip.status == "nicht bestimmt"


def test_ein_richtiges_ergebnis_bleibt_stehen():
    ergebnis = tum_core.compare_roundings(M1, c1, b1)
    assert ergebnis.ip.status == "optimal" and ergebnis.ip.value == 2


def test_wert_unter_dem_lp_wert_wird_verworfen():
    falsch = tum_core.IPResult("optimal", 1, np.array([1]))
    assert tum_core.check_against(falsch, M1, c1, b1, False, 2.0, []).status == "nicht bestimmt"


@pytest.mark.parametrize("exact", [False, True])
def test_milp_gleich_cp_sat_auf_zufallsinstanzen(exact):
    pytest.importorskip("ortools")
    import tum_zweitloeser as Z

    for seed in range(1, 301):
        rng = tum_rng.SplitMix64(900000 + seed)
        t, m = 4 + rng.below(6), 3 + rng.below(8)
        M, _ = I.random_blocks(rng, t, m, 1)
        c = np.array([1 + rng.below(5) for _ in range(m)], dtype=np.int64)
        b = I.draw_demand(rng, t, 6)
        a, z = tum_core.solve_ip(M, c, b, exact=exact), Z.loese(M, c, b, exact=exact)
        assert (a.status, a.value) == (z.status, z.value), seed


def test_eingefrorene_exakte_besetzung_mit_cp_sat(monkeypatch):
    """Der Abschnitt „exakt“ der Tabellen, ganz mit CP-SAT statt MILP gerechnet, gleicht der eingefrorenen Datei in allen löserunabhängigen Feldern."""
    pytest.importorskip("ortools")
    import json

    import tum_make_tables as W
    import tum_zweitloeser as Z

    monkeypatch.setattr(tum_core, "solve_ip", Z.loese)
    neu = json.loads(json.dumps(W.compute(["exakt"], log=lambda _: None)))
    alt = json.loads(W.TABLE_FILE.read_text(encoding="utf-8"))
    assert [d for d in W.differences({"exakt": alt["exakt"]}, neu) if not d[1]] == []
