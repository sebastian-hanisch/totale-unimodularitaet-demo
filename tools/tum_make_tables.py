"""Rechnet die eingefrorenen Messreihen (tum_tabellen.json). Aufruf:

    python tools/tum_make_tables.py           schreibt die Datei
    python tools/tum_make_tables.py --check   rechnet neu und vergleicht (schreibt nichts)

Alle Instanzen sind ausgedacht, Zufall nur über SplitMix64. Zähleinheit: Instanzen bzw. Bedarfsvektoren. Felder, die davon
abhängen, welche optimale Ecke der Löser liefert, stehen in SOLVER_DEPENDENT; --check meldet Abweichungen dort, ohne zu scheitern.
Laufzeit etwa 10 Minuten (ein Prozess)."""

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tum_core  # noqa: E402
import tum_instances as I  # noqa: E402
import tum_rng  # noqa: E402
import tum_struktur  # noqa: E402
import tum_tu  # noqa: E402

TABLE_FILE = ROOT / "tum_tabellen.json"

# Felder, deren Wert an der vom Löser gelieferten optimalen Ecke hängt (bei mehreren Optima)
SOLVER_DEPENDENT = {
    "ecke_gebrochen", "lp_wert_gebrochen", "wert_trifft", "summe_loest", "nur_schranke", "schranke_gleich_opt",
    "schranke_aufgerundet_gleich_opt", "anderer_zweig_ganzzahlig", "anderer_zweig_optimal", "anderer_zweig_max",
    "abrunden_unzulaessig", "abrunden_billiger", "aufrunden_billiger", "gleich", "blind_optimal", "blind_median", "blind_max",
    "gestrichen_optimal", "gestrichen_median", "gestrichen_max", "gebrochen", "abkuerzung_gebrochen", "abkuerzung_faelle",
    "mit_gebrochenem_anteil", "loesung_gefunden", "ecke_gebrochen_zulaessig",
}

# ----------------------------------------------------------------------------------------------- Familien der drei Rundungen
# Schlüssel: (Beschriftung, Einstellungen für make_instance, Zahl der Zufalls-Seeds)
FAMILIES = {
    "intervall": ("Intervall: Längen 3 und 5 ohne Umlauf, Kosten 3 und 4, 7 Perioden", dict(family="intervall", t=7, k=2, cost_mode="laenge"), 2000),
    "block5": ("ein Block, 5 von 7, Kosten 1", dict(family="gleich", t=7, k=5, cost_mode="eins"), 2000),
    "block3_kosten": ("gleich lang (3 von 7), Kosten je Start 1 bis 9", dict(family="gleich", t=7, k=3, cost_mode="zufall"), 2000),
    "block5_kosten": ("gleich lang (5 von 7), Kosten je Start 1 bis 9", dict(family="gleich", t=7, k=5, cost_mode="zufall"), 2000),
    "zwei": ("Längen 3 und 5, Kosten 1, 7 Perioden", dict(family="zwei", t=7, k=2, cost_mode="eins"), 2000),
    "zwei_kosten": ("Längen 3 und 5, Kosten 3 und 4, 7 Perioden", dict(family="zwei", t=7, k=2, cost_mode="laenge"), 2000),
    "zufall": ("10 Zufallsblöcke, Kosten 1, 8 Perioden", dict(family="zufall", t=8, k=2, cost_mode="eins"), 2000),
    "zufall_kosten": ("10 Zufallsblöcke, Kosten 1 bis 9, 8 Perioden", dict(family="zufall", t=8, k=2, cost_mode="zufall"), 2000),
    "geteilt7": ("geteilt 2-1-2, Kosten 1, 7 Perioden", dict(family="geteilt", t=7, k=2, cost_mode="eins"), 2000),
    "geteilt12": ("geteilt 2-1-2, Kosten 1, 12 Perioden", dict(family="geteilt", t=12, k=2, cost_mode="eins"), 2000),
    "geteilt24": ("geteilt 2-1-2, Kosten 1, 24 Perioden", dict(family="geteilt", t=24, k=2, cost_mode="eins"), 400),
    "k4": ("K4-Muster, 6 Perioden, 4 Schichten, Kosten 1", dict(family="k4", t=6, k=2, cost_mode="eins"), 2000),
}


def family_instance(key: str, seed: int):
    settings = FAMILIES[key][1]
    return I.make_instance(settings["family"], settings["t"], settings["k"], 10, settings["cost_mode"], "zufall", seed)


def measure_family(key: str, seeds) -> dict:
    n = ecke = lp_frac = gap = max_gap = 0
    counts = dict(wert_trifft=0, summe_loest=0, nur_schranke=0, schranke_gleich_opt=0, schranke_aufgerundet_gleich_opt=0,
                  anderer_zweig_ganzzahlig=0, anderer_zweig_optimal=0, anderer_zweig_max=0, abrunden_unzulaessig=0,
                  abrunden_billiger=0, aufrunden_billiger=0, gleich=0)
    blind, pruned = [], []
    for seed in seeds:
        inst = family_instance(key, seed)
        lp = tum_core.solve_lp(inst.M, inst.c, inst.b)
        n += 1
        unit = tum_core.common_cost(inst.c)
        integral = tum_core.is_integral(lp.x)
        if integral:
            value = int(round(lp.value))                     # ganzzahlige Ecke: LP-Wert = Optimum
        else:
            ip = tum_core.solve_ip(inst.M, inst.c, inst.b)
            assert ip.status == "optimal", (key, seed)
            value = ip.value
        rounded = tum_core.round_value(lp.value, unit)
        assert lp.value <= value + 1e-6
        if value > rounded:
            gap += 1
            max_gap = max(max_gap, value - rounded)
        if integral:
            continue
        ecke += 1
        lp_frac += abs(lp.value - round(lp.value)) > 1e-5
        counts["wert_trifft"] += rounded == value
        branches = tum_core.sum_branches(inst.M, inst.c, inst.b, lp.x)
        rule = tum_core.choose_branch(branches)
        assert rule.bound is not None and lp.value - 1e-6 <= rule.bound <= value + 1e-6, (key, seed)
        if len(branches) == 2:
            low, high = branches
            if low.value is None:
                counts["abrunden_unzulaessig"] += 1
            elif high.value is not None:
                counts["abrunden_billiger"] += low.value < high.value - 1e-7
                counts["aufrunden_billiger"] += high.value < low.value - 1e-7
                counts["gleich"] += abs(low.value - high.value) <= 1e-7
        if rule.solution is not None:
            assert tum_core.check_cover(inst.M, inst.b, rule.solution) and int(inst.c @ rule.solution) == value
            counts["summe_loest"] += 1
        else:
            counts["nur_schranke"] += 1
            counts["schranke_gleich_opt"] += abs(rule.bound - value) < 1e-6
            counts["schranke_aufgerundet_gleich_opt"] += math.ceil(rule.bound - tum_core.TOL) == value
            if rule.other is not None:
                extra = int(inst.c @ rule.other) - value
                counts["anderer_zweig_ganzzahlig"] += 1
                counts["anderer_zweig_optimal"] += extra == 0
                counts["anderer_zweig_max"] = max(counts["anderer_zweig_max"], extra)
        up = tum_core.ceil_solution(lp.x)
        short = tum_core.prune_cover(inst.M, inst.c, inst.b, up)
        assert tum_core.check_cover(inst.M, inst.b, up) and tum_core.check_cover(inst.M, inst.b, short)
        blind.append(int(inst.c @ up) - value)
        pruned.append(int(inst.c @ short) - value)
    row = {"label": FAMILIES[key][0], "instanzen": n, "optimum_ueber_rundung": gap, "groesster_abstand": max_gap,
           "ecke_gebrochen": ecke, "lp_wert_gebrochen": int(lp_frac), **{k: int(v) for k, v in counts.items()}}
    for name, arr in (("blind", blind), ("gestrichen", pruned)):
        row[f"{name}_optimal"] = int(sum(v == 0 for v in arr))
        row[f"{name}_median"] = float(np.median(arr)) if arr else None
        row[f"{name}_max"] = int(max(arr)) if arr else None
    return row


def families_part(log) -> dict:
    out = {}
    for key, (_, _, seeds) in FAMILIES.items():
        out[key] = measure_family(key, range(1, seeds + 1))
        # kleiner, löserunabhängiger Teil für den schnellen Nachrechentest
        small = measure_family(key, range(1, 201))
        out[key]["erste200_optimum_ueber_rundung"] = small["optimum_ueber_rundung"]
        log(f"Familie {key} fertig")
    return out


def row_form_part(log) -> dict:
    """Zeilenform mit ungleichen Kosten: Summenregel über weitere Größen (gleich lang, Kosten 1..9, Seeds 10001..11000)."""
    sizes = [(t, k) for t in (5, 6, 9, 11) for k in sorted({2, 3, t - 2})]
    total = cases = solved = instances = 0
    for t, k in sizes:
        M0 = I.matrix_for("gleich", t, k)
        assert tum_struktur.row_order(M0)[0] is not None
        for seed in range(10001, 11001):
            inst = I.make_instance("gleich", t, k, 10, "zufall", "zufall", seed)
            lp = tum_core.solve_lp(inst.M, inst.c, inst.b)
            instances += 1
            if tum_core.is_integral(lp.x):
                continue
            cases += 1
            ip = tum_core.solve_ip(inst.M, inst.c, inst.b)
            rule = tum_core.choose_branch(tum_core.sum_branches(inst.M, inst.c, inst.b, lp.x))
            solved += rule.solution is not None and int(inst.c @ rule.solution) == ip.value
        total += 1
        log(f"Zeilenform t={t} k={k}")
    for key in ("block5", "block3_kosten", "block5_kosten"):
        inst = family_instance(key, 1)
        assert tum_struktur.row_order(inst.M)[0] is not None
    return {"groessen": total, "instanzen": instances, "ecke_gebrochen": cases, "summe_loest": int(solved)}


# ----------------------------------------------------------------------------------------------- der Satz zu einem Block je Schicht

def _random_block_instance(rng, tmin, tmax, mmin, mmax, bmax, with_upper):
    t = tmin + rng.below(tmax - tmin + 1)
    m = mmin + rng.below(mmax - mmin + 1)
    M, _ = I.random_blocks(rng, t, m, 1)
    b = I.draw_demand(rng, t, bmax)
    upper = None
    if with_upper:
        upper = [None if rng.below(4) == 0 else rng.below(bmax + 1) for _ in range(m)]
    return M, b, upper


def claim_run(count: int, seed0: int, with_upper: bool, **kw) -> dict:
    out = dict(gezogen=count, zulaessig=0, verschachtelt=0, ecke_gebrochen_zulaessig=0, verletzungen=0, verfahren_falsch=0,
               schritt_verletzt=0, mit_gebrochenem_anteil=0, abkuerzung_faelle=0, abkuerzung_gebrochen=0)
    for k in range(count):
        rng = tum_rng.SplitMix64(seed0 + k)
        M, b, upper = _random_block_instance(rng, with_upper=with_upper, **kw)
        c = np.ones(M.shape[1], dtype=np.int64)
        lp = tum_core.solve_lp(M, c, b, upper=upper)
        ip = tum_core.solve_ip(M, c, b, upper=upper)
        if lp is None:
            assert ip.status == "unzulaessig"
            continue
        out["zulaessig"] += 1
        assert ip.status == "optimal", seed0 + k
        out["verletzungen"] += ip.value != tum_core.round_value(lp.value)
        out["verschachtelt"] += tum_struktur.has_nested(M)
        if not tum_core.is_integral(lp.x):
            out["ecke_gebrochen_zulaessig"] += 1
            if upper is None:
                out["abkuerzung_faelle"] += 1
                out["abkuerzung_gebrochen"] += not tum_struktur.one_sum_shortcut(M, b, lp.x)
        order = list(range(M.shape[0]))
        steps = tum_struktur.solve_by_proof(M, b, order, upper=upper)
        out["verfahren_falsch"] += int(steps.solution.sum()) != ip.value or not tum_core.check_cover(M, b, steps.solution) or (
            upper is not None and any(u is not None and v > u for u, v in zip(upper, steps.solution)))
        out["schritt_verletzt"] += steps.nested_fraction or not steps.row_form or not steps.rest_integral
        out["mit_gebrochenem_anteil"] += bool(steps.fractional)
    return {k: int(v) for k, v in out.items()}


def counter_probe(count: int, seed0: int, mode: str) -> dict:
    """Eine Voraussetzung lockern (t 4..8, 3..8 Schichten, Bedarf 0..3) und zählen, wie oft IP über dem aufgerundeten LP-Wert liegt
    (bei exact auch: ganzzahlig unzulässig)."""
    cases = fails = 0
    for k in range(count):
        rng = tum_rng.SplitMix64(seed0 + k)
        t = 4 + rng.below(5)
        m = 3 + rng.below(6)
        M, c = I.random_blocks(rng, t, m, 1)
        b = I.draw_demand(rng, t, 3)
        if mode == "eine_geteilte":
            while True:
                col = np.array([rng.below(2) for _ in range(t)], dtype=np.int64)
                if not tum_struktur.is_cyclic_block(col):
                    break
            j = rng.below(m)
            M = M.copy()
            M[:, j] = col
            if M.sum(1).min() == 0:
                continue
        if mode == "kosten":
            c = np.array([1 + rng.below(3) for _ in range(m)], dtype=np.int64)
        exact = mode == "exakt"
        lp = tum_core.solve_lp(M, c, b, exact=exact)
        if lp is None:
            continue
        cases += 1
        if not exact and tum_core.is_integral(lp.x):
            continue
        ip = tum_core.solve_ip(M, c, b, exact=exact)
        assert ip.status != "nicht bestimmt"
        # kosten alle Schichten gleich viel (auch bei „ungleich“ gezogen möglich), gilt der Satz mit Aufrunden auf das Vielfache dieses Preises
        fails += ip.status == "unzulaessig" or ip.value > tum_core.round_value(lp.value, tum_core.common_cost(c))
    return {"gezogen": count, "zulaessig": cases, "brechen": int(fails)}


def proof_part(log) -> dict:
    out = {"ohne_obergrenzen": claim_run(8000, 220000, False, tmin=3, tmax=12, mmin=2, mmax=14, bmax=7)}
    log("Satz ohne Obergrenzen")
    a = claim_run(12000, 240000, True, tmin=3, tmax=9, mmin=2, mmax=14, bmax=4)
    log("Satz mit Obergrenzen (1)")
    b = claim_run(6000, 260000, True, tmin=5, tmax=12, mmin=8, mmax=20, bmax=2)
    out["mit_obergrenzen"] = {k: a[k] + b[k] for k in a}
    log("Satz mit Obergrenzen (2)")
    out["gegenprobe_eine_geteilte"] = counter_probe(40000, 300000, "eine_geteilte")
    log("Gegenprobe geteilt")
    out["gegenprobe_kosten"] = counter_probe(10000, 350000, "kosten")
    out["gegenprobe_exakt"] = counter_probe(10000, 370000, "exakt")
    log("Gegenproben")
    return out


# ----------------------------------------------------------------------------------------------- vollständige Bedarfskästen

def cover_numbers(M, values: int) -> np.ndarray:
    """Kleinste Zahl Schichten (Kosten 1, beliebig oft) je Bedarfsvektor aus {0..values-1}^t, durch dynamische Programmierung
    ohne LP-Löser: opt(b) = 1 + min_j opt(max(b - Spalte j, 0)). Index: b als Zahl zur Basis `values`, Periode 0 niedrigste Stelle."""
    t = M.shape[0]
    weights = values ** np.arange(t, dtype=np.int64)
    idx = np.arange(values ** t, dtype=np.int64)
    digits = ((idx[:, None] // weights) % values).astype(np.int8)
    level = digits.sum(1)
    big = 10 ** 6
    opt = np.full(values ** t, big, dtype=np.int64)
    opt[0] = 0
    cols = [M[:, j].astype(np.int8) for j in range(M.shape[1])]
    for s in range(1, int(level.max()) + 1):
        here = idx[level == s]
        best = np.full(len(here), big, dtype=np.int64)
        for col in cols:
            smaller = np.maximum(digits[here] - col, 0) @ weights
            moved = smaller != here
            best = np.where(moved, np.minimum(best, opt[smaller]), best)
        opt[here] = best + 1
    return opt


def rotation_classes(t: int, values: int):
    """Vertreter der Bedarfsvektoren bis auf Drehung mit der Klassengröße."""
    seen = bytearray(values ** t)
    top = values ** (t - 1)
    for code in range(values ** t):
        if seen[code]:
            continue
        size, cur = 0, code
        while not seen[cur]:
            seen[cur] = 1
            size += 1
            cur = cur // values + (cur % values) * top
        yield code, size


def box(M, values: int, rotation: bool) -> dict:
    """Alle Bedarfe 0..values-1: Wie viele haben ein ganzzahliges Optimum über dem aufgerundeten LP-Wert (Kosten 1)?
    `rotation` nur bei Matrizen, die unter gleichzeitigem Drehen der Perioden gleich bleiben (alle Starts eines Musters)."""
    t = M.shape[0]
    opt = cover_numbers(M, values)
    c = np.ones(M.shape[1], dtype=np.int64)
    classes = rotation_classes(t, values) if rotation else ((code, 1) for code in range(values ** t))
    fails = frac = total = 0
    smallest = None
    for code, size in classes:
        b = np.array([(code // values ** p) % values for p in range(t)], dtype=np.int64)
        lp = tum_core.solve_lp(M, c, b)
        total += size
        frac += size * (not tum_core.is_integral(lp.x))
        if opt[code] > tum_core.round_value(lp.value):
            fails += size
            key = (int(b.sum()), tuple(int(v) for v in b))
            if smallest is None or key < smallest[0]:
                smallest = (key, round(lp.value, 6), int(opt[code]))
    out = {"bedarfe": total, "fehlfaelle": fails, "gebrochen": frac}
    if smallest:
        out["kleinster"] = {"bedarf": list(smallest[0][1]), "lp": smallest[1], "ganzzahlig": smallest[2]}
    return out


BOX01 = (7, 8, 9, 10, 11, 12, 14, 16)
BOX02 = (7, 8, 9, 12)


def boxes_part(log) -> dict:
    out = {}
    for t in BOX01:
        out[f"geteilt_{t}_01"] = box(I.matrix_for("geteilt", t, 2), 2, True)
        log(f"Kasten geteilt {t} 0/1")
    for t in BOX02:
        out[f"geteilt_{t}_02"] = box(I.matrix_for("geteilt", t, 2), 3, True)
        log(f"Kasten geteilt {t} 0..2")
    out["k4_01"] = box(I.matrix_for("k4", 6, 2), 2, False)
    out["k4_03"] = box(I.matrix_for("k4", 6, 2), 4, False)
    out["k4eins_01"] = box(I.matrix_for("k4eins", 6, 2), 2, False)
    out["k4eins_03"] = box(I.matrix_for("k4eins", 6, 2), 4, False)
    return out


SERIES = ((7, 2000), (8, 2000), (12, 2000), (18, 2000), (24, 600))
SERIES_DMAX = (1, 3, 10)


def series_part(log) -> dict:
    import tum_evaluation

    out = {}
    for t, count in SERIES:
        M = I.matrix_for("geteilt", t, 2)
        for dmax in SERIES_DMAX:
            s = tum_evaluation.run_series(M, dmax, count, budget_s=10_000)
            assert s.checked == count and s.undetermined == 0
            out[f"geteilt_{t}_{dmax}"] = {"bedarfe": count, "fehlfaelle": s.fails}
        log(f"Serien t={t}")
    return out


def antichain_part(log) -> dict:
    """Alle überdeckenden Antiketten von Schichten auf 2 bis 5 Perioden, Bedarf 1 je Periode, Kosten 1 (eine Schicht, die in einer anderen
    liegt, ändert bei gleichen Kosten und >= weder LP-Wert noch Optimum)."""
    out = {}
    for n in range(2, 6):
        subsets = list(range(1, 1 << n))
        count = fails = 0

        def antichains(start, chosen):
            yield chosen
            for k in range(start, len(subsets)):
                s = subsets[k]
                if all((s & q) != s and (s & q) != q for q in chosen):
                    yield from antichains(k + 1, chosen + [s])

        for fam in antichains(0, []):
            union = 0
            for s in fam:
                union |= s
            if union != (1 << n) - 1:
                continue
            count += 1
            M = np.array([[(s >> p) & 1 for s in fam] for p in range(n)], dtype=np.int64)
            lp = tum_core.solve_lp(M, np.ones(len(fam)), np.ones(n))
            best = next(k for k in range(1, len(fam) + 1)
                        if any(np.bitwise_or.reduce(np.array(comb)) == (1 << n) - 1 for comb in itertools.combinations(fam, k)))
            fails += best > tum_core.round_value(lp.value)
        out[str(n)] = {"antiketten": count, "fehlfaelle": int(fails)}
        log(f"Antiketten n={n}")
    return out


# ----------------------------------------------------------------------------------------------- exakte Besetzung

def exact_part(log) -> dict:
    """Alle Bedarfe 0..4 auf 7 Perioden mit M x = b (über Drehklassen)."""
    out = {}
    for key, M in (("block5", I.matrix_for("gleich", 7, 5)), ("block3", I.matrix_for("gleich", 7, 3)), ("zwei", I.matrix_for("zwei", 7, 2))):
        c = np.ones(M.shape[1], dtype=np.int64)
        total = feasible = frac = bad = 0
        example = None
        for code, size in rotation_classes(7, 5):
            b = np.array([(code // 5 ** p) % 5 for p in range(7)], dtype=np.int64)
            total += size
            lp = tum_core.solve_lp(M, c, b, exact=True)
            if lp is None:
                continue
            feasible += size
            if tum_core.is_integral(lp.x):
                continue
            frac += size
            ip = tum_core.solve_ip(M, c, b, exact=True)
            assert ip.status != "nicht bestimmt"
            if ip.status == "unzulaessig":
                bad += size
                if example is None:
                    example = [int(v) for v in b]
        out[key] = {"bedarfe": total, "lp_zulaessig": feasible, "gebrochen": frac, "ganzzahlig_unzulaessig": bad, "beispiel": example}
        log(f"exakte Besetzung {key}")
    return out


# ----------------------------------------------------------------------------------------------- Test auf totale Unimodularität

def random_01(rng, m, n, density):
    return np.array([[1 if rng.below(100) < density else 0 for _ in range(n)] for _ in range(m)], dtype=np.int64)


def tu_part(log) -> dict:
    agree = nontu = built = 0
    sizes = {}
    for k in range(6000):
        rng = tum_rng.SplitMix64(400000 + k)
        m, n = 2 + rng.below(5), 2 + rng.below(5)
        M = random_01(rng, m, n, 30 + rng.below(50))
        w, _, complete = tum_tu.det_witness(M)
        assert complete
        agree += (w is None) == (tum_tu.ghouila_houri(M) is None) == (tum_tu.ghouila_houri(M.T) is None)
        if w is None:
            continue
        nontu += 1
        sizes[str(len(w.rows))] = sizes.get(str(len(w.rows)), 0) + 1
        con = tum_tu.witness_to_instance(M, w)
        lp = tum_core.solve_lp(M, con.c, con.b)
        ip = tum_core.solve_ip(M, con.c, con.b)
        built += bool(abs(lp.value - con.value) < 1e-7 and np.allclose(lp.x, [float(v) for v in con.x], atol=1e-7)
                      and any(v.denominator != 1 for v in con.x) and ip.status == "optimal" and ip.value > con.value)
    log("TU-Vergleich")
    cyc_nontu = cyc_found = cyc_false = 0
    for k in range(4000):
        rng = tum_rng.SplitMix64(400000 + k)
        m, n = 2 + rng.below(5), 2 + rng.below(5)
        M = random_01(rng, m, n, 30 + rng.below(50))
        w, _, _ = tum_tu.det_witness(M)
        cycle, complete = tum_tu.odd_cycle_witness(M)
        assert complete
        if w is not None:
            cyc_nontu += 1
            cyc_found += cycle is not None
        elif cycle is not None:
            cyc_false += 1
    log("Kreissuche")
    neg = found = 0
    for k in range(600):
        rng = tum_rng.SplitMix64(600000 + k)
        nodes, arcs_n = 4 + rng.below(4), 3 + rng.below(5)
        parent, down, arcs = I.random_tree_arcs(rng, nodes, arcs_n)
        M = I.network_matrix(parent, down, arcs)
        w, _, complete = tum_tu.det_witness(M)
        assert complete
        found += w is not None
        neg += bool((M < 0).any())
    log("Netzwerkmatrizen")
    return {"zufallsmatrizen": 6000, "einig": int(agree), "nicht_tu": nontu, "zeugengroessen": sizes, "bau_bestaetigt": built,
            "kreis_matrizen": 4000, "kreis_nicht_tu": cyc_nontu, "kreis_gefunden": cyc_found, "kreis_falsch": cyc_false,
            "netzwerk_faelle": 600, "netzwerk_mit_minus": neg, "netzwerk_zeugen": found}


# ----------------------------------------------------------------------------------------------- Zusammenbau und Vergleich

PARTS = {"familien": families_part, "zeilenform": row_form_part, "satz": proof_part, "kaesten": boxes_part, "serien": series_part,
         "antiketten": antichain_part, "exakt": exact_part, "tu": tu_part}


def compute(parts=None, log=print) -> dict:
    out = {}
    for name in parts or PARTS:
        out[name] = PARTS[name](log)
    return out


def differences(old, new, path=""):
    """Abweichungen zweier Ergebnisse als (Pfad, löserabhängig?, alt, neu)."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            yield from differences(old.get(key), new.get(key), f"{path}/{key}")
    elif old != new:
        leaf = path.rsplit("/", 1)[-1]
        yield path, leaf in SOLVER_DEPENDENT or "/kleinster/" in path or "/beispiel" in path, old, new


def main() -> int:
    check = "--check" in sys.argv
    if "--zweitloeser" in sys.argv:            # ganzzahlige Optima mit CP-SAT statt scipy.optimize.milp; nur zusammen mit --check
        if not check:
            raise SystemExit("--zweitloeser nur zusammen mit --check")
        import tum_zweitloeser

        tum_core.solve_ip = tum_zweitloeser.loese
    only = [a for a in sys.argv[1:] if a in PARTS]
    start = time.perf_counter()
    stamp = lambda msg: print(f"[{time.perf_counter() - start:6.0f} s] {msg}", flush=True)
    result = compute(only or None, stamp)
    if check:
        frozen = json.loads(TABLE_FILE.read_text(encoding="utf-8"))
        hard = soft = 0
        for path, dependent, old, new in differences({k: frozen[k] for k in result}, json.loads(json.dumps(result))):
            print(f"{'löserabhängig' if dependent else 'ABWEICHUNG'}: {path}: eingefroren {old}, neu {new}")
            soft += dependent
            hard += not dependent
        print(f"--check: {hard} Abweichungen in löserunabhängigen Feldern, {soft} in löserabhängigen")
        return 1 if hard else 0
    if only and TABLE_FILE.exists():
        merged = json.loads(TABLE_FILE.read_text(encoding="utf-8"))
        merged.update(result)
        result = {k: merged[k] for k in PARTS if k in merged}
    TABLE_FILE.write_text(json.dumps(result, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    stamp(f"geschrieben: {TABLE_FILE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
