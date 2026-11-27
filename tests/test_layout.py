"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`matching_preset` vergleicht jeden gerade wirksamen Regler mit dem Preset; ausgeblendete Regler haben
keine Wirkung). Dass jede Änderung eines wirksamen Reglers die Markierung aufhebt, prüft tests/test_presets.py als reine Funktion; hier
steht, dass jeder Regler der Seitenleiste in SETTING_SPECS geführt wird, und dieselbe Wirkung in der laufenden App."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import tum_constants as C
import tum_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _schluessel(at) -> set:
    return {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)  # die ersten Buttons der Seitenleiste
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


@pytest.mark.parametrize("family", list(C.FAMILY_LABELS))
def test_jeder_regler_der_seitenleiste_steht_in_setting_specs(family):
    at = _app()
    at.sidebar.selectbox(key="family_select").set_value(family).run()
    for key in ("cost_basic_select", "cost_length_select"):
        if key in _schluessel(at):
            at.sidebar.selectbox(key=key).set_value("zufall").run()
    at.sidebar.selectbox(key="demand_select").set_value("hand").run()
    assert not at.exception
    fehlt = _schluessel(at) - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS"


def test_aenderung_in_der_app_hebt_die_hervorhebung_auf_und_klick_markiert_wieder():
    for key, value in (("t_slider", 8), ("k_slider", 3), ("exact_toggle", True), ("demand_text", "1,1,1,1,1,1,1")):
        at = _app()
        art = {"t_slider": "slider", "k_slider": "slider", "exact_toggle": "toggle", "demand_text": "text_input"}[key]
        getattr(at.sidebar, art)(key=key).set_value(value).run()
        assert not at.exception
        assert "primary" not in _typen(at).values(), key
        name = next(iter(C.PRESETS))
        at.sidebar.button(key=f"preset_{name}").click().run()
        assert _typen(at)[name] == "primary"
