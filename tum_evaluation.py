"""Auswertung: Analyse einer Instanz, Ampeln je Aussage und alle Verdikte als reine Funktionen (Art, Text)."""

import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

import tum_core
import tum_instances as I
import tum_rng
import tum_struktur
import tum_tu

SERIES_TIME_BUDGET = 40.0                  # Sekunden für eine Zufallsserie; danach wird abgebrochen und die Zahl der geprüften Bedarfe genannt


@dataclass(frozen=True)
class Settings:
    family: str = "gleich"
    t: int = 7
    k: int = 5
    m: int = 10
    cost_mode: str = "eins"
    demand_mode: str = "hand"
    seed: int = 1
    cost_text: str = ""
    demand_text: str = "3,3,3,3,3,2,2"
    exact: bool = False


@dataclass(frozen=True)
class Facts:
    """Was die Matrix und die Daten an Voraussetzungen erfüllen. True / False / None (nicht bestimmt)."""
    column_form: bool | None
    column_order: tuple[int, ...] | None
    as_numbered: bool                       # ist schon in der gegebenen Periodenfolge jede Schicht ein zyklischer Block?
    row_form: bool | None
    row_order: tuple[int, ...] | None
    tu: bool | None
    tu_method: str
    equal_costs: bool
    exact: bool


@dataclass(frozen=True)
class Light:
    name: str
    state: str                              # "bewiesen", "nicht bewiesen", "nicht nötig" oder "offen"
    reason: str


@dataclass(frozen=True)
class Analysis:
    inst: I.Instance
    rounding: tum_core.Rounding
    certificate: tuple | None               # (LP-Lösung als Brüche, LP-Wert als Bruch), exakt nachgeprüft
    facts: Facts


def _tri(result) -> bool | None:
    order, complete = result
    if order is not None:
        return True
    return False if complete else None


def facts_for(M, c, exact: bool, tu: tum_tu.TUResult | None = None) -> Facts:
    col = tum_struktur.column_order(M)
    row = tum_struktur.row_order(M)
    if tu is None:
        tu = tum_tu.tu_test(M)
    return Facts(_tri(col), None if col[0] is None else tuple(col[0]),
                 all(tum_struktur.is_cyclic_block(M[:, j]) for j in range(M.shape[1])),
                 _tri(row), None if row[0] is None else tuple(row[0]),
                 {"tu": True, "nicht_tu": False, "offen": None}[tu.status], tu.method,
                 len({int(v) for v in c}) == 1, exact)


def instance_for(s: Settings) -> I.Instance:
    return I.make_instance(s.family, s.t, s.k, s.m, s.cost_mode, s.demand_mode, s.seed, s.cost_text, s.demand_text, s.exact)


def analyse_instance(inst: I.Instance) -> Analysis:
    rounding = tum_core.compare_roundings(inst.M, inst.c, inst.b, inst.exact)
    cert = None if rounding.lp is None else tum_core.exact_certificate(inst.M, inst.c, inst.b, rounding.lp, inst.exact)
    return Analysis(inst, rounding, cert, facts_for(inst.M, inst.c, inst.exact))


def analyse(s: Settings) -> Analysis:
    return analyse_instance(instance_for(s))


# ----------------------------------------------------------------------------------------------- Schreibweisen

def fmt_fraction(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def fmt_number(v: float) -> str:
    if abs(v - round(v)) <= tum_core.TOL:
        return str(int(round(v)))
    return f"{v:.3f}".rstrip("0").replace(".", ",")


def lp_value_text(a: Analysis) -> str:
    """Der LP-Wert als exakt nachgeprüfter Bruch, sonst gerundet mit ≈."""
    if a.rounding.lp is None:
        return "unzulässig"
    if a.certificate is not None:
        return fmt_fraction(a.certificate[1])
    return "≈ " + fmt_number(a.rounding.lp.value)


def lp_x_texts(a: Analysis) -> list[str]:
    if a.rounding.lp is None:
        return []
    if a.certificate is not None:
        return [fmt_fraction(f) for f in a.certificate[0]]
    return ["≈ " + fmt_number(v) if abs(v - round(v)) > tum_core.TOL else fmt_number(v) for v in a.rounding.lp.x]


def ip_text(ip) -> str:
    """Ganzzahliges Optimum für die Anzeige: Zahl, „unzulässig“ oder „nicht bestimmt“."""
    return str(ip.value) if ip.status == "optimal" else {"unzulaessig": "unzulässig"}.get(ip.status, ip.status)


def cost_of(c, x) -> int | None:
    return None if x is None else int(np.dot(c, x))


# ----------------------------------------------------------------------------------------------- Ampeln

def lights(f: Facts) -> list[Light]:
    """Welche Aussage ist für diese Matrix und diese Voraussetzungen bei JEDEM ganzzahligen Bedarf bewiesen?"""
    out = []
    if f.tu is True:
        out.append(Light("LP-Ecken ganzzahlig", "bewiesen", f"die Matrix ist total unimodular (Stufe: {f.tu_method})"))
    elif f.tu is False:
        out.append(Light("LP-Ecken ganzzahlig", "nicht bewiesen", "die Matrix ist nicht total unimodular"))
    else:
        out.append(Light("LP-Ecken ganzzahlig", "offen", "ob die Matrix total unimodular ist, wurde nicht bestimmt"))

    name = "Wert-Rundung trifft das Optimum"
    if f.tu is True:
        out.append(Light(name, "bewiesen", "die Matrix ist total unimodular, schon der LP-Wert ist das Optimum"))
    elif f.exact:
        out.append(Light(name, "nicht bewiesen", "exakte Besetzung (=): die Voraussetzung „mindestens“ fehlt"))
    elif not f.equal_costs:
        out.append(Light(name, "nicht bewiesen", "ungleiche Kosten: der aufgerundete LP-Wert ist nur als untere Schranke garantiert"))
    elif f.column_form is True:
        out.append(Light(name, "bewiesen", "gleiche Kosten, ≥ und ein zyklischer Block je Schicht" + ("" if f.as_numbered else " (nach Umnummerieren der Perioden)")))
    elif f.row_form is True:
        out.append(Light(name, "bewiesen", "gleiche Kosten, ≥ und Zeilenform (Schichten passend anordnen)"))
    elif f.column_form is None or f.row_form is None:
        out.append(Light(name, "offen", "die Suche nach einer passenden Reihenfolge ist an ihrer Grenze abgebrochen"))
    else:
        out.append(Light(name, "nicht bewiesen", "keine Reihenfolge der Perioden macht jede Schicht zu einem Block, und es gibt keine Zeilenform"))

    name = "Summenregel liefert eine optimale Lösung"
    if f.row_form is True:
        out.append(Light(name, "bewiesen", "Zeilenform: bei fester Summe ist jede Ecke ganzzahlig" + (" (auch bei =; unzulässig in beiden Zweigen heißt dann ganzzahlig unzulässig)" if f.exact else "")))
    elif f.tu is True:
        out.append(Light(name, "nicht nötig", "total unimodular: schon die LP-Ecke ist ganzzahlig"))
    elif f.row_form is None:
        out.append(Light(name, "offen", "die Suche nach der Zeilenform ist an ihrer Grenze abgebrochen"))
    else:
        out.append(Light(name, "nicht bewiesen", "keine Zeilenform: bei fester Summe kann eine Ecke gebrochen sein"))
    return out


# ----------------------------------------------------------------------------------------------- Verdikte

def verdict_rounding(*, lp_feasible: bool, lp_integral: bool, ip_status: str, ip_value: int | None, value_rounded: int | None,
                     equal_costs: bool, sum_cost: int | None, bound: float | None, blind_cost: int | None, pruned_cost: int | None) -> tuple[str, str]:
    """Verdikt zu den drei Rundungen derselben Instanz."""
    if not lp_feasible:
        return "warning", "Schon das LP ist unzulässig: Es gibt keine Besetzung, auch keine gebrochene. Hier gibt es nichts zu runden."
    if ip_status == "nicht bestimmt":
        return "warning", ("Das ganzzahlige Optimum ist nicht bestimmt (Zeitgrenze des Lösers oder Widerspruch zu den eigenen Rundungen). "
                           "Ein Vergleich der Rundungen ist hier nicht möglich.")
    if lp_integral:
        return "info", f"Die LP-Ecke ist schon ganzzahlig und kostet {ip_value}; hier ist nichts zu runden."
    if ip_status == "unzulaessig":
        extra = (" Auch beide Summenzweige liefern keine ganzzahlige Lösung." if sum_cost is None else "")
        return "warning", "Das LP ist zulässig, ganzzahlig gibt es aber keine Lösung: Keine Rundung kann hier helfen." + extra
    parts = []
    if value_rounded == ip_value:
        parts.append(f"Die Wert-Rundung trifft das Optimum {ip_value}" + ("" if equal_costs else " (bei ungleichen Kosten ist sie nur als Schranke garantiert)") + ".")
        value_hit = True
    else:
        parts.append(f"Die Wert-Rundung liegt um {ip_value - value_rounded} unter dem Optimum {ip_value}.")
        value_hit = False
    if sum_cost is not None:
        parts.append(f"Die Summenregel liefert eine Lösung für {sum_cost}, die damit bewiesen optimal ist.")
    elif bound is not None:
        parts.append(f"Die Summenregel liefert hier nur die Schranke {fmt_number(bound)}: Ihr billigster Zweig hat eine gebrochene Ecke.")
    else:
        parts.append("Beide Summenzweige sind unzulässig.")
    if blind_cost is not None:
        if pruned_cost == ip_value:
            parts.append(f"Die Lösung blind aufgerundet kostet {blind_cost}; nach dem Streichen sind es {pruned_cost}, das Optimum.")
        else:
            parts.append(f"Die Lösung blind aufgerundet kostet {blind_cost}, nach dem Streichen {pruned_cost}: {pruned_cost - ip_value} über dem Optimum.")
    if sum_cost is not None and value_hit:
        kind = "success"
    elif value_hit or sum_cost is not None:
        kind = "info"
    else:
        kind = "warning"
    return kind, " ".join(parts)


def verdict_for(a: Analysis) -> tuple[str, str]:
    r = a.rounding
    return verdict_rounding(
        lp_feasible=r.lp is not None, lp_integral=r.lp is not None and tum_core.is_integral(r.lp.x), ip_status=r.ip.status,
        ip_value=r.ip.value, value_rounded=r.value_rounded, equal_costs=a.facts.equal_costs,
        sum_cost=cost_of(a.inst.c, r.sum_rule.solution), bound=r.sum_rule.bound,
        blind_cost=cost_of(a.inst.c, r.ceiled), pruned_cost=cost_of(a.inst.c, r.pruned))


def verdict_assumptions(states: dict[str, str], *, lp_feasible: bool, ip_status: str, ip_value: int | None, value_rounded: int | None) -> tuple[str, str]:
    """Verdikt zu den Voraussetzungen. `states` = {Aussage: Zustand} aus `lights`."""
    value = states["Wert-Rundung trifft das Optimum"]
    summe = states["Summenregel liefert eine optimale Lösung"]
    vertices = states["LP-Ecken ganzzahlig"]
    empty = "" if lp_feasible else " Bei dieser Instanz ist schon das LP unzulässig."
    if vertices == "bewiesen":
        return "success", ("Voraussetzungen erfüllt: Für jeden ganzzahligen Bedarf hat das LP, wenn es zulässig ist, eine ganzzahlige "
                           "optimale Ecke. Gerundet werden muss nicht." + empty)
    if value == "bewiesen" and summe == "bewiesen":
        return "success", ("Voraussetzungen erfüllt: Für jeden ganzzahligen Bedarf mit zulässigem LP trifft der aufgerundete LP-Wert das "
                           "Optimum, und die Summenregel liefert eine optimale Lösung." + empty)
    if not lp_feasible:
        instance = "Bei dieser Instanz ist schon das LP unzulässig."
    elif ip_status == "unzulaessig":
        instance = "Diese Instanz ist ganzzahlig unzulässig, obwohl das LP zulässig ist."
    elif ip_status == "nicht bestimmt":
        instance = "Für diese Instanz wurde das ganzzahlige Optimum nicht bestimmt."
    elif ip_value == value_rounded:
        instance = f"Diese Instanz hat hier keine Lücke zum aufgerundeten LP-Wert ({value_rounded})."
    else:
        instance = f"Diese Instanz hat die Lücke {ip_value - value_rounded}: aufgerundet {value_rounded}, Optimum {ip_value}."
    if value == "bewiesen":
        return "info", ("Für jeden ganzzahligen Bedarf trifft der aufgerundete LP-Wert das Optimum. Eine Voraussetzung der Summenregel fehlt: "
                        "Sie liefert die Lösung nicht garantiert. " + instance)
    if summe == "bewiesen":
        return "info", ("Für jeden ganzzahligen Bedarf liefert die Summenregel eine optimale Lösung (oder zeigt, dass es keine gibt). "
                        "Eine Voraussetzung der Wert-Rundung fehlt. Das heißt nicht, dass diese Instanz eine Lücke hat. " + instance)
    if "offen" in (value, summe):
        return "warning", "Nicht alle Voraussetzungen konnten bestimmt werden; bewiesen ist hier nichts. " + instance
    return "warning", "Eine Voraussetzung fehlt. Das heißt nicht, dass diese Instanz eine Lücke hat. " + instance


def assumptions_for(a: Analysis) -> tuple[str, str]:
    states = {light.name: light.state for light in lights(a.facts)}
    r = a.rounding
    return verdict_assumptions(states, lp_feasible=r.lp is not None, ip_status=r.ip.status, ip_value=r.ip.value, value_rounded=r.value_rounded)


def verdict_tu(status: str, method: str, reason: str, size: int | None) -> tuple[str, str]:
    """Drei Ausgänge: nicht TU mit Zeuge, TU, offen."""
    if status == "tu":
        return "success", f"**Total unimodular**, {reason}. Für jeden ganzzahligen Bedarf sind alle Ecken ganzzahlig."
    if status == "nicht_tu" and size is not None:
        return "warning", f"**Nicht total unimodular**, Zeuge der Größe {size} ({reason}). Das heißt: Es gibt Bedarfe und Kosten mit gebrochener Optimalecke, nicht dass Ihr Bedarf betroffen ist."
    if status == "nicht_tu":
        return "warning", f"**Nicht total unimodular** ({reason}). Ein quadratischer Zeuge wurde in der Suchgrenze nicht gefunden."
    return "info", "**Offen:** kein Zeuge gefunden und zu groß für die vollständige Prüfung. Das ist kein Beweis für totale Unimodularität."


def verdict_construction(*, lp_value: int | None, ip_status: str, ip_value: int | None, blocks: bool) -> tuple[str, str]:
    """Verdikt zum gebauten Bedarf (lp_value None: es gibt keinen Bau, weil die Matrix total unimodular ist)."""
    if lp_value is None:
        return "success", "Die Matrix ist total unimodular: Es gibt keinen solchen Bedarf."
    if ip_status != "optimal":
        return "warning", f"Gebaut ist ein Bedarf mit einzigem gebrochenem LP-Optimum vom Wert {lp_value}; das ganzzahlige Optimum wurde nicht bestimmt."
    text = f"Diese Matrix hat einen Bedarf mit Lücke: LP {lp_value}, ganzzahlig {ip_value}."
    if blocks:
        text += " Mit gleichen Kosten kann es hier (ein Block je Schicht, ≥) keine solche Lücke über das Aufrunden hinaus geben: Die Lücke kommt aus den konstruierten Kosten."
    return "warning", text


def verdict_series(*, fails: int, checked: int, undetermined: int, box: tuple[int, int] | None, theorem: bool) -> tuple[str, str]:
    """Zufallsserie gegen vollständigen Kasten (Bedarfe 0 und 1). box = (Fehlfälle, Zahl der Bedarfe) oder None."""
    text = f"In dieser Serie {fails} von {checked} Bedarfen mit Optimum über dem aufgerundeten LP-Wert."
    if undetermined:
        text += f" Bei {undetermined} wurde das ganzzahlige Optimum nicht bestimmt."
    if box is None:
        return "info", text + " Ein vollständiger Kasten ist für diese Periodenzahl nicht gerechnet: Mehr sagt die Serie nicht."
    box_fails, box_total = box
    text += f" Im vollständigen Kasten aller Bedarfe aus 0 und 1: {box_fails} von {box_total}."
    if theorem:
        return "info", text + " Hier ist die Null ein Satz: Nach Umnummerieren ist jede Schicht ein Block, und die Kosten sind gleich."
    if fails == 0 and box_fails > 0:
        return "warning", text + " Die Serie hat keinen Fehlfall gefunden, obwohl es welche gibt: Eine Null aus Zufallsbedarfen beweist nichts."
    return "info", text


def verdict_koenig(*, nu: int, tau: int, fractional: float) -> tuple[str, str]:
    """König-Reiter: größtes Matching nu, kleinste Knotenüberdeckung tau, gemeinsamer LP-Wert."""
    if nu == tau:
        return "success", f"ν = τ = {nu}: Das größte Matching ist so groß wie die kleinste Knotenüberdeckung, das LP liefert beide Werte."
    return "warning", f"ν = {nu} < τ = {tau}, dazwischen liegt der LP-Wert ν* = τ* = {fmt_number(fractional)}: Beide Aufgaben haben eine Lücke."


# ----------------------------------------------------------------------------------------------- Zufallsserie

@dataclass(frozen=True)
class Series:
    fails: int
    checked: int
    requested: int
    undetermined: int
    first_fail: tuple[int, ...] | None


def run_series(M, dmax: int, count: int, first_seed: int = 1, budget_s: float = SERIES_TIME_BUDGET) -> Series:
    """Zufallsbedarfe 0..dmax (je Periode, Zufalls-Seeds ab first_seed), Kosten 1 je Schicht: Wie oft liegt das ganzzahlige
    Optimum über dem aufgerundeten LP-Wert? Bei ganzzahliger LP-Ecke kann das nicht passieren, dann entfällt die ganzzahlige Rechnung."""
    c = np.ones(M.shape[1], dtype=np.int64)
    start = time.perf_counter()
    fails = checked = undetermined = 0
    first = None
    for s in range(first_seed, first_seed + count):
        if time.perf_counter() - start > budget_s:
            break
        b = I.draw_demand(tum_rng.SplitMix64(s), M.shape[0], dmax)
        lp = tum_core.solve_lp(M, c, b)
        checked += 1
        if lp is None or tum_core.is_integral(lp.x):
            continue
        ip = tum_core.solve_ip(M, c, b)
        up = tum_core.ceil_solution(lp.x)
        ip = tum_core.check_against(ip, M, c, b, False, lp.value, (up, tum_core.prune_cover(M, c, b, up)))
        if ip.status != "optimal":
            undetermined += 1
        elif ip.value > tum_core.round_value(lp.value):
            fails += 1
            if first is None:
                first = tuple(int(v) for v in b)
    return Series(fails, checked, count, undetermined, first)
