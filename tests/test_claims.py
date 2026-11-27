"""Jede Zahl der README. Zwei Wege: gegen die eingefrorene Datei tum_tabellen.json (Tabellenzeilen werden daraus nachgebildet und in der
README gesucht) und, wo die Zahl nicht vom Löser abhängt, neu gerechnet."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import tum_core as C
import tum_evaluation as ev
import tum_instances as I
import tum_struktur as S
import tum_tables
import tum_tu as T

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import tum_make_tables as mt  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
DATA = json.loads((ROOT / "tum_tabellen.json").read_text(encoding="utf-8"))


def n(v) -> str:
    """Zahl mit Leerzeichen als Tausendertrennung, wie in der README."""
    return f"{v:,}".replace(",", " ")


def in_readme(text: str):
    assert text in README, text


# ----------------------------------------------------------------------------------------------- Tabelle der Familien

README_LABELS = {
    "intervall": "Längen 3 und 5 ohne Umlauf, Kosten 3 und 4, 7 Perioden", "block5": "ein Block 5 von 7, Kosten 1",
    "block3_kosten": "gleich lang 3 von 7, Kosten je Start 1 bis 9", "block5_kosten": "gleich lang 5 von 7, Kosten je Start 1 bis 9",
    "zwei": "Längen 3 und 5, Kosten 1, 7 Perioden", "zwei_kosten": "Längen 3 und 5, Kosten 3 und 4, 7 Perioden",
    "zufall": "10 Zufallsblöcke, Kosten 1, 8 Perioden", "zufall_kosten": "10 Zufallsblöcke, Kosten 1 bis 9, 8 Perioden",
    "geteilt7": "geteilt 2-1-2, Kosten 1, 7 Perioden", "geteilt12": "geteilt 2-1-2, Kosten 1, 12 Perioden",
    "geteilt24": "geteilt 2-1-2, Kosten 1, 24 Perioden", "k4": "K4-Muster, 6 Perioden, 4 Schichten, Kosten 1",
}


@pytest.mark.parametrize("key", list(README_LABELS))
def test_family_table_row(key):
    d = DATA["familien"][key]
    cells = [README_LABELS[key], n(d["instanzen"]), n(d["optimum_ueber_rundung"]), n(d["ecke_gebrochen"])]
    if d["ecke_gebrochen"]:
        cells += [n(d["wert_trifft"]), n(d["summe_loest"]),
                  f"{d['blind_optimal']} ({d['blind_median']:g} / {d['blind_max']})", f"{d['gestrichen_optimal']} ({d['gestrichen_max']})"]
    else:
        cells += ["–"] * 4
    in_readme("| " + " | ".join(cells) + " |")


@pytest.mark.parametrize("key", ["block3_kosten", "block5_kosten", "zwei_kosten"])
def test_gap_counts_recomputed_completely(key):
    """„Optimum über Wert-Rundung“ hängt nicht am Löser: für die Familien mit ungleichen Kosten vollständig neu gerechnet."""
    total = 0
    for seed in range(1, DATA["familien"][key]["instanzen"] + 1):
        inst = mt.family_instance(key, seed)
        lp = C.solve_lp(inst.M, inst.c, inst.b)
        if C.is_integral(lp.x):
            continue
        total += C.solve_ip(inst.M, inst.c, inst.b).value > C.round_value(lp.value, C.common_cost(inst.c))
    assert total == DATA["familien"][key]["optimum_ueber_rundung"]


def test_gap_counts_of_all_families_for_the_first_200_seeds():
    for key in mt.FAMILIES:
        gap = 0
        for seed in range(1, 201):
            inst = mt.family_instance(key, seed)
            lp = C.solve_lp(inst.M, inst.c, inst.b)
            if C.is_integral(lp.x):
                continue
            gap += C.solve_ip(inst.M, inst.c, inst.b).value > C.round_value(lp.value, C.common_cost(inst.c))
        assert gap == DATA["familien"][key]["erste200_optimum_ueber_rundung"], key


def test_pruning_statement_ten_of_eleven_families():
    rows = {k: d for k, d in DATA["familien"].items() if d["ecke_gebrochen"]}
    assert len(rows) == 11
    good = [k for k, d in rows.items() if d["gestrichen_optimal"] >= 0.77 * d["ecke_gebrochen"]]
    assert len(good) == 10 and rows["zwei_kosten"]["gestrichen_optimal"] == 0 and rows["zwei_kosten"]["gestrichen_median"] == 2
    assert all(d["blind_optimal"] == 0 for d in rows.values())
    in_readme("in 10 der 11 Familien mit gebrochener Ecke in mindestens 77 % dieser Fälle optimal")
    in_readme("(Median 2 zu teuer)")


def test_row_form_families_sum_rule_solves_every_case():
    for key in ("block5", "block3_kosten", "block5_kosten", "geteilt7"):
        assert S.row_order(mt.family_instance(key, 1).M)[0] is not None, key
        d = DATA["familien"][key]
        assert d["summe_loest"] == d["ecke_gebrochen"] > 0, key
    z = DATA["zeilenform"]
    assert (z["groessen"], z["instanzen"], z["ecke_gebrochen"], z["summe_loest"]) == (11, 11000, 708, 708)
    in_readme("Über weitere 11 Größen mit Kosten 1 bis 9 (11 000 Instanzen, Zufalls-Seeds 10 001 bis 11 000 je Größe): 708 gebrochene Ecken, 708-mal die optimale Lösung.")


def test_bound_statements():
    f = DATA["familien"]
    for key, count in (("zwei", 55), ("zufall", 12)):
        assert f[key]["nur_schranke"] == f[key]["schranke_gleich_opt"] == count
    in_readme("in allen 55 bzw. 12 solchen Fällen das Optimum")
    d = f["zufall_kosten"]
    assert (d["anderer_zweig_ganzzahlig"], d["anderer_zweig_optimal"], d["anderer_zweig_max"]) == (3, 2, 3)
    in_readme("lieferte 3-mal der andere Zweig eine ganzzahlige Lösung, 2-mal davon optimal, höchstens 3 zu teuer")
    d = f["block5_kosten"]
    assert d["optimum_ueber_rundung"] == 64 and d["summe_loest"] == d["ecke_gebrochen"] == 371
    in_readme("in 64 von 2 000 Instanzen über dem aufgerundeten LP-Wert; die Summenregel lieferte in allen 371 Fällen")


# ----------------------------------------------------------------------------------------------- der Satz

def test_theorem_sample_table_and_counter_probes():
    s = DATA["satz"]
    o, u = s["ohne_obergrenzen"], s["mit_obergrenzen"]
    for d in (o, u):
        assert d["verletzungen"] == d["verfahren_falsch"] == d["schritt_verletzt"] == 0
    assert (o["zulaessig"], o["verschachtelt"], o["ecke_gebrochen_zulaessig"]) == (8000, 7157, 809)
    assert (u["zulaessig"], u["verschachtelt"]) == (15265, 14766)
    in_readme("davon 7 157 mit ineinander liegenden Blöcken und 809 mit gebrochener Ecke | 8 000 | 0 | 0 |")
    in_readme("davon 14 766 mit ineinander liegenden Blöcken | 15 265 | 0 | 0 |")
    assert (o["abkuerzung_gebrochen"], o["abkuerzung_faelle"]) == (33, 809)
    in_readme("in 33 von 809 Fällen mit gebrochener Ecke wieder eine gebrochene Ecke (löserabhängig)")
    g = {k: (s[f"gegenprobe_{k}"]["brechen"], s[f"gegenprobe_{k}"]["zulaessig"]) for k in ("kosten", "exakt", "eine_geteilte")}
    assert g == {"kosten": (22, 10000), "exakt": (9, 991), "eine_geteilte": (0, 35609)}
    for line in ("| Kosten 1 bis 3 je Schicht gezogen statt gleich (sind zufällig alle gleich, wird auf ihr Vielfaches aufgerundet) | 22 von 10 000 |", "| genaue Besetzung statt `≥` | 9 von 991 LP-zulässigen |",
                 "| eine Schicht in mindestens zwei Blöcke geteilt | 0 von 35 609 |"):
        in_readme(line)


def test_theorem_prefix_recomputed():
    """Die ersten 400 Instanzen der Stichprobe ohne Obergrenzen neu gerechnet: keine Verletzung, Verfahren immer richtig."""
    r = mt.claim_run(400, 220000, False, tmin=3, tmax=12, mmin=2, mmax=14, bmax=7)
    assert r["verletzungen"] == r["verfahren_falsch"] == r["schritt_verletzt"] == 0 and r["zulaessig"] == 400


def test_counter_probe_prefixes_find_failures():
    assert mt.counter_probe(2000, 350000, "kosten")["brechen"] >= 1
    assert mt.counter_probe(3000, 370000, "exakt")["brechen"] >= 1
    assert mt.counter_probe(1500, 300000, "eine_geteilte")["brechen"] == 0


@pytest.mark.parametrize("k", [194, 8722])
def test_gegenprobe_kosten_zaehlt_gleiche_kosten_nicht_als_verletzung(k):
    """In diesen zwei Zügen kosten alle Schichten 3. Dann gilt der Satz mit Aufrunden auf das nächste Vielfache von 3; ein Aufrunden nur auf ganze Zahlen
    hätte eine Verletzung vorgetäuscht."""
    assert mt.counter_probe(1, 350000 + k, "kosten") == {"gezogen": 1, "zulaessig": 1, "brechen": 0}


# ----------------------------------------------------------------------------------------------- K4 und die Kästen

def test_one_split_shift_numbers():
    M = I.matrix_for("k4eins", 6, 2)
    assert sorted(tuple(int(p) for p in np.nonzero(M[:, j])[0]) for j in range(4)) == [(0, 1, 2), (0, 4, 5), (1, 3, 5), (2, 3, 4)]
    one = np.ones(6, dtype=int)
    assert C.solve_lp(M, np.ones(4), one).value == pytest.approx(2) and C.solve_ip(M, np.ones(4), one).value == 3
    assert sum(not S.is_cyclic_block(M[:, j]) for j in range(4)) == 1
    b3 = mt.box(M, 4, False)
    b1 = mt.box(M, 2, False)
    assert (b3["bedarfe"], b3["fehlfaelle"]) == (4096, 20) and (b1["bedarfe"], b1["fehlfaelle"]) == (64, 1)
    assert b1["kleinster"]["bedarf"] == [1] * 6
    in_readme("Von allen 4 096 Bedarfen 0 bis 3 liegt bei 20 das Optimum über dem aufgerundeten LP-Wert, von den 64 Bedarfen aus 0 und 1 nur bei „überall 1“.")


def test_no_failure_up_to_five_periods():
    assert [DATA["antiketten"][str(k)] for k in (2, 3, 4, 5)] == [{"antiketten": a, "fehlfaelle": 0} for a in (2, 9, 114, 6894)]
    in_readme("2, 9, 114 und 6 894 für 2 bis 5 Perioden")


def test_antichains_up_to_four_periods_recomputed():
    import itertools

    for periods, expected in ((2, 2), (3, 9), (4, 114)):
        subsets = list(range(1, 1 << periods))
        count = fails = 0
        for r in range(1, len(subsets) + 1):
            if r > 6:                                           # größere Antiketten gibt es auf 4 Perioden nicht (höchstens 6)
                break
            for fam in itertools.combinations(subsets, r):
                if any((a & b) in (a, b) for a, b in itertools.combinations(fam, 2)):
                    continue
                if np.bitwise_or.reduce(np.array(fam)) != (1 << periods) - 1:
                    continue
                count += 1
                M = np.array([[(s >> p) & 1 for s in fam] for p in range(periods)])
                lp = C.solve_lp(M, np.ones(len(fam)), np.ones(periods))
                best = next(k for k in range(1, len(fam) + 1)
                            if any(np.bitwise_or.reduce(np.array(c)) == (1 << periods) - 1 for c in itertools.combinations(fam, k)))
                fails += best > C.round_value(lp.value)
        assert (count, fails) == (expected, 0), periods


BOX_TABLE = {
    7: ("0 / 0 / 0 von je 2 000", "0 von 128", "0 von 2 187"), 8: ("7 / 3 / 6 von je 2 000", "1 von 256", "13 von 6 561"),
    9: ("–", "9 von 512", "147 von 19 683"), 10: ("–", "11 von 1 024", "–"), 11: ("–", "1 von 2 048", "–"),
    12: ("**0 / 0 / 0 von je 2 000**", "**1 von 4 096**", "28 von 531 441"), 14: ("–", "700 von 16 384", "–"),
    16: ("–", "1 553 von 65 536", "–"), 18: ("71 / 17 / 3 von je 2 000", "–", "–"), 24: ("55 / 24 / 14 von je 600", "–", "–"),
}


@pytest.mark.parametrize("t", list(BOX_TABLE))
def test_zero_series_table(t):
    series, box01, box02 = BOX_TABLE[t]
    in_readme(f"| {t} | {series} | {box01} | {box02} |")
    plain = lambda text: text.replace("*", "")
    entries = [DATA["serien"].get(f"geteilt_{t}_{d}") for d in (1, 3, 10)]
    if series == "–":
        assert entries == [None] * 3
    else:
        assert plain(series) == " / ".join(str(e["fehlfaelle"]) for e in entries) + f" von je {n(entries[0]['bedarfe'])}"
    for values, text in ((2, box01), (3, box02)):
        box = tum_tables.box_for(t, values)
        assert (plain(text) == "–") == (box is None), (t, values)
        if box:
            assert plain(text) == f"{n(box[0])} von {n(box[1])}"


@pytest.mark.parametrize("t,values", [(7, 2), (8, 2), (9, 2), (10, 2), (11, 2), (12, 2), (7, 3), (8, 3), (9, 3)])
def test_boxes_recomputed(t, values):
    r = mt.box(I.matrix_for("geteilt", t, 2), values, True)
    assert (r["fehlfaelle"], r["bedarfe"]) == tum_tables.box_for(t, values)
    if t == 12:
        assert r["kleinster"] == {"bedarf": [1] * 12, "lp": 3.0, "ganzzahlig": 4}
        in_readme("0/1-Kasten enthält genau einen Fehlfall, „überall 1“ (LP 3, ganzzahlig 4)")


def test_series_of_eight_periods_recomputed():
    s = ev.run_series(I.matrix_for("geteilt", 8, 2), 1, 2000, budget_s=600)
    assert (s.fails, s.checked) == (7, 2000)


def test_relabeling_statement():
    in_readme("Periode p → 2p mod 7")
    M = I.pattern_matrix(7, [(1, 0, 1, 0, 1)])[0]
    N = S.relabel_rows(M, S.multiplier_relabel(7, 3))
    assert sorted(N.T.tolist()) == sorted(I.matrix_for("gleich", 7, 3).T.tolist())


# ----------------------------------------------------------------------------------------------- genaue Besetzung

def test_exact_table():
    for key, label in (("block5", "ein Block, 5 in Folge"), ("block3", "ein Block, 3 in Folge"), ("zwei", "Längen 3 und 5")):
        d = DATA["exakt"][key]
        assert d["bedarfe"] == 78125
        in_readme(f"| {label} | {n(d['lp_zulaessig'])} | {d['ganzzahlig_unzulaessig']} |")
    in_readme("alle 78 125 Bedarfe aus 0 bis 4")


@pytest.mark.parametrize("key,k", [("block5", 5), ("block3", 3)])
def test_exact_one_length_recomputed_by_integer_inversion(key, k):
    """Ein Block gleicher Länge: x = M^-1 b ist eindeutig. Mit det und ganzzahliger Adjunkte ohne LP-Löser gezählt."""
    M = I.matrix_for("gleich", 7, k)
    det = T.bareiss_det(M)
    assert det != 0
    adj = np.rint(np.linalg.inv(M) * det).astype(np.int64)
    assert np.array_equal(adj @ M, det * np.eye(7, dtype=np.int64))
    b = ((np.arange(5 ** 7)[:, None] // 5 ** np.arange(7)) % 5).astype(np.int64)
    x_det = b @ adj.T * np.sign(det)
    feasible = np.all(x_det >= 0, axis=1)
    fractional = feasible & np.any(x_det % abs(det) != 0, axis=1)
    assert int(feasible.sum()) == DATA["exakt"][key]["lp_zulaessig"]
    assert int(fractional.sum()) == DATA["exakt"][key]["ganzzahlig_unzulaessig"]


def test_exact_two_lengths_the_single_failure_is_all_ones():
    assert DATA["exakt"]["zwei"]["ganzzahlig_unzulaessig"] == 1 and DATA["exakt"]["zwei"]["beispiel"] == [1] * 7
    M = I.matrix_for("zwei", 7, 2)
    x = np.array([0] * 7 + [1 / 5] * 7)
    assert C.check_cover(M, np.ones(7), x, exact=True)
    assert not any(3 * a + 5 * b == 7 for a in range(3) for b in range(2))
    assert C.solve_ip(M, np.ones(14), np.ones(7), exact=True).status == "unzulaessig"


# ----------------------------------------------------------------------------------------------- Test auf totale Unimodularität

def test_tu_comparison_numbers():
    d = DATA["tu"]
    assert (d["zufallsmatrizen"], d["einig"], d["nicht_tu"], d["bau_bestaetigt"]) == (6000, 6000, 916, 916)
    assert d["zeugengroessen"] == {"3": 890, "4": 25, "5": 1}
    in_readme("916 nicht TU, kleinste Zeugengröße 3 / 4 / 5 in 890 / 25 / 1 Fällen")
    in_readme("in 916 von 916 Fällen")
    assert (d["kreis_matrizen"], d["kreis_gefunden"], d["kreis_nicht_tu"], d["kreis_falsch"]) == (4000, 597, 614, 0)
    in_readme("bei 597 von 614 nicht TU einen Zeugen, bei keiner TU-Matrix einen")
    assert (d["netzwerk_faelle"], d["netzwerk_mit_minus"], d["netzwerk_zeugen"]) == (600, 595, 0)
    in_readme("600 Netzwerkmatrizen aus Zufallsbaum und Bögen (4 bis 7 Knoten, 3 bis 7 Bögen), 595 davon mit Einträgen −1")


def test_tu_counts_recomputed():
    r = mt.tu_part(lambda msg: None)
    assert r == DATA["tu"]


def test_five_of_seven_construction():
    M = I.matrix_for("gleich", 7, 5)
    w, _, _ = T.det_witness(M)
    assert (w.rows, w.cols) == ((0, 1, 3), (1, 3, 4))
    con = T.witness_to_instance(M, w)
    assert con.b.tolist() == [1, 1, 0, 1, 0, 0, 0] and con.c.tolist() == [4, 2, 2, 2, 2, 3, 4]
    assert con.value == 3 and C.solve_ip(M, con.c, con.b).value == 4
    in_readme("Bedarf (1,1,0,1,0,0,0) mit Kosten (4,2,2,2,2,3,4): LP 3, ganzzahlig 4")


def test_stage_limits_are_the_ones_in_the_code():
    assert (T.CYCLE_BUDGET, T.DET_LIMIT, T.GH_MAX) == (300_000, 3_000_000, 13) and C.IP_TIME_LIMIT == 5.0
    assert ev.SERIES_TIME_BUDGET == 40.0
    assert T.count_submatrices(12, 12) == 2_704_011
    in_readme("Knotengrenze 300 000")
    in_readme("wenn es höchstens 3 000 000 sind (12×12 hat 2 704 011)")
    in_readme("bis 13 Zeilen oder Spalten")
    in_readme("Zeitgrenze 5 s")
    in_readme("bricht nach 40 Sekunden")


# ----------------------------------------------------------------------------------------------- weitere Aussagen

def test_nested_costs_counterexample():
    import tum_examples as E
    a = ev.analyse_instance(E.NESTED_COSTS.instance())
    assert [(b.total, b.value is None or round(b.value, 6)) for b in a.rounding.branches] == [(2, True), (3, 12.5)]
    assert not a.rounding.branches[1].integral and a.rounding.ip.value == 13
    in_readme("der Zweig mit Summe 3 hat nur eine gebrochene Ecke zu 25/2, und das Optimum kostet 13")


def test_shift_demo_gap_is_pure_rounding():
    """Bedarf des Presets mit Lücke in shift-demo (eine Schichtlänge 5, Umlauf), beim Bau dort ausgelesen."""
    demand = np.array([2, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 9, 8, 7, 6, 5, 4, 3, 3, 3, 2])
    a = ev.analyse_instance(I.Instance(I.matrix_for("gleich", 24, 5), np.ones(24, dtype=int), demand))
    assert a.certificate[1] == Fraction(79, 3) and a.rounding.ip.value == 27 == a.rounding.value_rounded
    in_readme("der LP-Wert 79/3, das ganzzahlige Optimum 27")


def test_default_preset_numbers_are_unique():
    """5 von 7: Die Matrix ist regulär und die Duallösung 1/5 je Periode positiv, also ist das LP-Optimum eindeutig."""
    a = ev.analyse(ev.Settings())
    M = I.matrix_for("gleich", 7, 5)
    assert T.bareiss_det(M) == 5
    x, value = a.certificate
    assert value == Fraction(19, 5) and x == [Fraction(7, 5)] + [Fraction(2, 5)] * 6
    assert a.rounding.lp.dual == pytest.approx([0.2] * 7)
    assert (a.rounding.value_rounded, a.rounding.ip.value, int(a.rounding.ceiled.sum()), int(a.rounding.pruned.sum())) == (4, 4, 8, 5)


def test_seed_rule_in_readme():
    in_readme("Bedarf je Periode 0 bis 10")
    inst = I.make_instance("gleich", 7, 5, 10, "eins", "zufall", 1)
    assert inst.b.max() <= 10
