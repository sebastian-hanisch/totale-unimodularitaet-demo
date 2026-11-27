"""Verdikte und Ampeln an von Hand gesetzten Werten: jede Art und jede Zahl im Text."""

import dataclasses

import pytest

import tum_evaluation as ev


def rounding(**changes):
    base = dict(lp_feasible=True, lp_integral=False, ip_status="optimal", ip_value=4, value_rounded=4, equal_costs=True,
                sum_cost=4, bound=4.0, blind_cost=8, pruned_cost=5)
    return ev.verdict_rounding(**{**base, **changes})


def test_rounding_success_names_all_numbers():
    kind, text = rounding()
    assert kind == "success"
    assert "trifft das Optimum 4" in text and "Lösung für 4, die damit bewiesen optimal ist" in text
    assert "blind aufgerundet kostet 8, nach dem Streichen 5: 1 über dem Optimum" in text


def test_rounding_pruned_optimal():
    assert "nach dem Streichen sind es 4, das Optimum" in rounding(pruned_cost=4)[1]


def test_rounding_value_below_optimum():
    kind, text = rounding(value_rounded=2, ip_value=3, sum_cost=None, bound=2.0)
    assert kind == "warning" and "liegt um 1 unter dem Optimum 3" in text and "nur die Schranke 2" in text


def test_rounding_info_when_only_one_part_works():
    assert rounding(sum_cost=None, bound=3.5)[0] == "info"
    assert "Schranke 3,5" in rounding(sum_cost=None, bound=3.5)[1]
    kind, _ = rounding(value_rounded=3)
    assert kind == "info"


def test_rounding_unequal_costs_marks_value_as_bound():
    assert "nur als Schranke garantiert" in rounding(equal_costs=False)[1]
    assert "nur als Schranke garantiert" not in rounding()[1]


def test_rounding_integral_lp_has_nothing_to_round():
    kind, text = rounding(lp_integral=True, ip_value=9)
    assert kind == "info" and "schon ganzzahlig und kostet 9" in text and "nichts zu runden" in text


def test_rounding_infeasible_and_undetermined():
    assert "Schon das LP ist unzulässig" in rounding(lp_feasible=False)[1]
    kind, text = rounding(ip_status="nicht bestimmt", ip_value=None)
    assert kind == "warning" and "nicht bestimmt" in text
    kind, text = rounding(ip_status="unzulaessig", ip_value=None, sum_cost=None, blind_cost=None)
    assert kind == "warning" and "ganzzahlig gibt es aber keine Lösung" in text and "Auch beide Summenzweige" in text


def test_rounding_exact_without_solution_rounding():
    kind, text = rounding(blind_cost=None, pruned_cost=None)
    assert "aufgerundet" not in text.replace("Wert-Rundung", "")


STATES = {"LP-Ecken ganzzahlig": "nicht bewiesen", "Wert-Rundung trifft das Optimum": "bewiesen",
          "Summenregel liefert eine optimale Lösung": "bewiesen"}


def assumptions(states=None, **changes):
    base = dict(lp_feasible=True, ip_status="optimal", ip_value=3, value_rounded=2)
    return ev.verdict_assumptions({**STATES, **(states or {})}, **{**base, **changes})


def test_assumptions_both_proven():
    kind, text = assumptions()
    assert kind == "success" and text.startswith("Voraussetzungen erfüllt: Für jeden ganzzahligen Bedarf")


def test_assumptions_tu():
    kind, text = assumptions({"LP-Ecken ganzzahlig": "bewiesen", "Wert-Rundung trifft das Optimum": "bewiesen",
                              "Summenregel liefert eine optimale Lösung": "nicht nötig"})
    assert kind == "success" and "Gerundet werden muss nicht" in text


def test_assumptions_one_missing_names_instance_gap():
    kind, text = assumptions({"Summenregel liefert eine optimale Lösung": "nicht bewiesen"})
    assert kind == "info" and "Voraussetzung der Summenregel fehlt" in text and "Lücke 1: aufgerundet 2, Optimum 3" in text
    kind, text = assumptions({"Wert-Rundung trifft das Optimum": "nicht bewiesen"}, ip_value=2)
    assert kind == "info" and "liefert die Summenregel eine optimale Lösung" in text and "keine Lücke zum aufgerundeten LP-Wert (2)" in text


def test_assumptions_nothing_proven():
    none = {"Wert-Rundung trifft das Optimum": "nicht bewiesen", "Summenregel liefert eine optimale Lösung": "nicht bewiesen"}
    kind, text = assumptions(none)
    assert kind == "warning" and text.startswith("Eine Voraussetzung fehlt. Das heißt nicht, dass diese Instanz eine Lücke hat.")
    assert "ganzzahlig unzulässig" in assumptions(none, ip_status="unzulaessig", ip_value=None)[1]
    assert "nicht bestimmt" in assumptions(none, ip_status="nicht bestimmt", ip_value=None)[1]
    assert "schon das LP unzulässig" in assumptions(none, lp_feasible=False)[1]
    offen = {**none, "Wert-Rundung trifft das Optimum": "offen"}
    assert "Nicht alle Voraussetzungen konnten bestimmt werden" in assumptions(offen)[1]


def test_tu_verdict_three_outcomes():
    assert ev.verdict_tu("tu", "Struktur", "Intervallmatrix", None)[0] == "success"
    kind, text = ev.verdict_tu("nicht_tu", "Kreissuche", "ungerader Kreis", 3)
    assert kind == "warning" and "Zeuge der Größe 3" in text and "nicht dass Ihr Bedarf betroffen ist" in text
    kind, text = ev.verdict_tu("nicht_tu", "Ghouila-Houri", "nicht teilbar", None)
    assert kind == "warning" and "quadratischer Zeuge wurde in der Suchgrenze nicht gefunden" in text
    kind, text = ev.verdict_tu("offen", "offen", "", None)
    assert kind == "info" and text.startswith("**Offen:**")


def test_construction_verdict():
    assert ev.verdict_construction(lp_value=None, ip_status="", ip_value=None, blocks=False)[1].endswith("Es gibt keinen solchen Bedarf.")
    kind, text = ev.verdict_construction(lp_value=3, ip_status="optimal", ip_value=4, blocks=True)
    assert kind == "warning" and "LP 3, ganzzahlig 4" in text and "Mit gleichen Kosten" in text
    assert "Mit gleichen Kosten" not in ev.verdict_construction(lp_value=3, ip_status="optimal", ip_value=4, blocks=False)[1]
    assert "nicht bestimmt" in ev.verdict_construction(lp_value=3, ip_status="nicht bestimmt", ip_value=None, blocks=True)[1]


def test_series_verdicts():
    kind, text = ev.verdict_series(fails=0, checked=2000, undetermined=0, box=(1, 4096), theorem=False)
    assert kind == "warning" and "0 von 2000" in text and "1 von 4096" in text and "beweist nichts" in text
    kind, text = ev.verdict_series(fails=0, checked=2000, undetermined=0, box=(0, 128), theorem=True)
    assert kind == "info" and "Hier ist die Null ein Satz" in text
    kind, text = ev.verdict_series(fails=7, checked=2000, undetermined=0, box=(1, 256), theorem=False)
    assert kind == "info" and "7 von 2000" in text and "beweist nichts" not in text
    kind, text = ev.verdict_series(fails=0, checked=1500, undetermined=2, box=None, theorem=False)
    assert kind == "info" and "Mehr sagt die Serie nicht" in text and "Bei 2 wurde" in text


def test_koenig_verdict():
    kind, text = ev.verdict_koenig(nu=2, tau=2, fractional=2.0)
    assert kind == "success" and "ν = τ = 2" in text
    kind, text = ev.verdict_koenig(nu=1, tau=2, fractional=1.5)
    assert kind == "warning" and "ν = 1 < τ = 2" in text and "1,5" in text


def test_status_text_uses_umlauts():
    import tum_core
    assert ev.ip_text(tum_core.IPResult("optimal", 4)) == "4"
    assert ev.ip_text(tum_core.IPResult("unzulaessig")) == "unzulässig"
    assert ev.ip_text(tum_core.IPResult("nicht bestimmt")) == "nicht bestimmt"


def test_number_formats():
    from fractions import Fraction
    assert ev.fmt_number(3.0000000001) == "3" and ev.fmt_number(2.5) == "2,5" and ev.fmt_number(1 / 3) == "0,333"
    assert ev.fmt_fraction(Fraction(19, 5)) == "19/5" and ev.fmt_fraction(Fraction(4, 2)) == "2"


# ----------------------------------------------------------------------------------------------- Ampeln

def facts(**changes):
    base = ev.Facts(column_form=True, column_order=(0,), as_numbered=True, row_form=False, row_order=None, tu=False,
                    tu_method="Kreissuche", equal_costs=True, exact=False)
    return dataclasses.replace(base, **changes)


def states(f):
    return {x.name: x.state for x in ev.lights(f)}


def test_lights_blocks_equal_costs():
    s = states(facts())
    assert s["Wert-Rundung trifft das Optimum"] == "bewiesen" and s["Summenregel liefert eine optimale Lösung"] == "nicht bewiesen"
    assert s["LP-Ecken ganzzahlig"] == "nicht bewiesen"
    assert "nach Umnummerieren" in ev.lights(facts(as_numbered=False))[1].reason


@pytest.mark.parametrize("changes,word", [({"exact": True}, "exakte Besetzung"), ({"equal_costs": False}, "ungleiche Kosten"),
                                          ({"column_form": False}, "keine Reihenfolge")])
def test_lights_value_rule_needs_each_assumption(changes, word):
    light = ev.lights(facts(**changes))[1]
    assert light.state == "nicht bewiesen" and word in light.reason


def test_lights_row_form_proves_both_with_equal_costs():
    s = states(facts(column_form=False, row_form=True))
    assert s["Wert-Rundung trifft das Optimum"] == "bewiesen" and s["Summenregel liefert eine optimale Lösung"] == "bewiesen"
    s = states(facts(row_form=True, equal_costs=False))
    assert s["Wert-Rundung trifft das Optimum"] == "nicht bewiesen" and s["Summenregel liefert eine optimale Lösung"] == "bewiesen"
    assert "auch bei =" in ev.lights(facts(row_form=True, exact=True))[2].reason


def test_lights_tu_and_undetermined():
    s = states(facts(tu=True, tu_method="Struktur", row_form=False, equal_costs=False, exact=True))
    assert s["LP-Ecken ganzzahlig"] == "bewiesen" and s["Wert-Rundung trifft das Optimum"] == "bewiesen"
    assert s["Summenregel liefert eine optimale Lösung"] == "nicht nötig"
    s = states(facts(column_form=None, row_form=None, tu=None))
    assert set(s.values()) == {"offen"}


def test_preset_instances_give_the_promised_verdicts():
    """Jedes Preset meldet genau die Wirkung, die seine Hilfe ankündigt."""
    import tum_constants as C
    import tum_presets as P

    def settings(name):
        p = C.PRESETS[name]
        values = {P.PRESET_KEYS[k]: v for k, v in p.items()}
        family = values["family_select"]
        cost = values["cost_length_select" if family in C.LENGTH_FAMILIES else "cost_basic_select"]
        return ev.Settings(family=family, t=values["t_slider"], k=values["k_slider"], m=values["m_slider"], cost_mode=cost,
                           demand_mode=values["demand_select"], seed=values["seed_input"], cost_text=values["cost_text"],
                           demand_text=values["demand_text"], exact=values["exact_toggle"])

    results = {name: ev.analyse(settings(name)) for name in C.PRESETS}
    verdicts = {name: ev.verdict_for(a) for name, a in results.items()}
    assert ev.lp_value_text(results["5 von 7"]) == "19/5" and verdicts["5 von 7"][0] == "success"
    assert verdicts["Abrunden gewinnt"][0] == "success"
    assert [(b.total, round(b.value)) for b in results["Abrunden gewinnt"].rounding.branches] == [(2, 7), (3, 8)]
    one = results["Eine geteilte Schicht"].rounding
    assert (one.value_rounded, one.ip.value) == (2, 3) and verdicts["Eine geteilte Schicht"][0] == "warning"
    twelve = results["Zwölf Perioden, überall 1"]
    assert ev.lp_value_text(twelve) == "3" and twelve.rounding.ip.value == 4 and verdicts["Zwölf Perioden, überall 1"][0] == "warning"
    seven = results["Geteilt auf 7: nur umnummeriert"]
    assert seven.facts.column_form and not seven.facts.as_numbered and seven.rounding.value_rounded == seven.rounding.ip.value == 2
    tri = results["Dreierring exakt"]
    assert tri.rounding.ip.status == "unzulaessig" and verdicts["Dreierring exakt"][0] == "warning"


@pytest.mark.parametrize("key", [(a, b, c) for a in (True, False) for b in (True, False) for c in (True, False)])
def test_switch_examples_fit_their_switches(key):
    import tum_examples as E
    block, equal, exact = key
    for ex in E.BY_SWITCH[key]:
        a = ev.analyse_instance(ex.instance())
        assert a.facts.column_form is block
        assert a.facts.equal_costs is equal and a.facts.exact is exact
        value = {x.name: x.state for x in ev.lights(a.facts)}["Wert-Rundung trifft das Optimum"]
        assert value == ("bewiesen" if block and equal and not exact else "nicht bewiesen")
        if value == "bewiesen":
            assert a.rounding.ip.value == a.rounding.value_rounded
