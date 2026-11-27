"""AppTest-Rauchtests: Standard, jedes Preset samt jedem Knopf, Regler an den Grenzen, Eckfälle der Eingaben, TU-Test und Reiter."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import tum_constants as C
import tum_examples as E

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
SERIES_BUTTON = "series_button"          # die Zufallsserie dauert etwa 10 bis 20 Sekunden: ein eigener Test genügt


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _ok(at, context=""):
    assert not at.exception, (context, [str(e) for e in at.exception])


def _click_all(at, context):
    keys = [b.key for b in at.button if b.key != SERIES_BUTTON and not (b.key or "").startswith("preset_") and not b.disabled]
    for key in keys:
        at.button(key=key).click().run(timeout=TIMEOUT)
        _ok(at, (context, key))


def test_app_loads_without_exception_and_shows_the_default_numbers():
    at = _fresh_app()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["LP-Wert"] == "19/5" and metrics["Ganzzahliges Optimum"] == "4" and metrics["Summenregel"] == "4"


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_and_every_button_works(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    _ok(at, name)
    _click_all(at, name)


def test_random_button_changes_the_seed():
    at = _fresh_app()
    at.sidebar.selectbox(key="demand_select").set_value("zufall").run(timeout=TIMEOUT)
    before = at.sidebar.number_input(key="seed_input").value
    button = next(b for b in at.sidebar.button if b.label.startswith("🎲"))
    button.click().run(timeout=TIMEOUT)
    _ok(at)
    assert at.sidebar.number_input(key="seed_input").value != before


def test_pdf_button_offers_a_download():
    at = _fresh_app()
    at.button(key="pdf_button").click().run(timeout=TIMEOUT)
    _ok(at)
    assert at.get("download_button")


def test_every_slider_at_its_min_and_max_does_not_raise():
    sliders = [(s.key, s.label) for s in _fresh_app().slider]
    assert sliders
    for key, label in sliders:
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider(key=key)
            slider.set_value(int(slider.min if edge == "min" else slider.max)).run(timeout=TIMEOUT)
            _ok(at, (label, edge))


@pytest.mark.parametrize("family", list(C.FAMILY_LABELS))
def test_every_family_at_the_extremes(family):
    at = _fresh_app()
    at.sidebar.selectbox(key="family_select").set_value(family).run(timeout=TIMEOUT)
    _ok(at, family)
    at.sidebar.selectbox(key="demand_select").set_value("zufall").run(timeout=TIMEOUT)
    for key in ("t_slider", "k_slider", "m_slider"):
        if any(s.key == key for s in at.sidebar.slider):
            slider = at.sidebar.slider(key=key)
            slider.set_value(int(slider.max)).run(timeout=TIMEOUT)
            _ok(at, (family, key))
    cost = next(s for s in at.sidebar.selectbox if s.key.startswith("cost_"))
    for value in (C.COST_LENGTH if cost.key == "cost_length_select" else C.COST_BASIC):
        at.sidebar.selectbox(key=cost.key).set_value(value).run(timeout=TIMEOUT)
        _ok(at, (family, value))
    at.sidebar.toggle(key="exact_toggle").set_value(True).run(timeout=TIMEOUT)
    _ok(at, (family, "exakt"))
    at.sidebar.selectbox(key="demand_select").set_value("eins").run(timeout=TIMEOUT)
    _ok(at, (family, "eins"))


def test_zero_demand_and_broken_hand_input():
    at = _fresh_app()
    at.sidebar.text_input(key="demand_text").set_value("0,0,0,0,0,0,0").run(timeout=TIMEOUT)
    _ok(at)
    at.sidebar.text_input(key="demand_text").set_value("abc").run(timeout=TIMEOUT)
    _ok(at)
    assert any("nicht lesbar" in w.value for w in at.warning)


def test_every_tu_matrix_and_the_custom_input():
    at = _fresh_app()
    for choice in ["Matrix Ihrer Instanz", *E.TU_CHOICES, "eigene Spalten (bis 12 × 12)"]:
        at.selectbox(key="e3_matrix").set_value(choice).run(timeout=TIMEOUT)
        _ok(at, choice)
        build = [b for b in at.button if b.key == "build_button"]
        if build and not build[0].disabled:
            build[0].click().run(timeout=TIMEOUT)
            _ok(at, (choice, "bauen"))
    at.text_area(key="e3_columns").set_value("falsch").run(timeout=TIMEOUT)
    _ok(at)
    assert any(e.value.startswith("Eingabe:") for e in at.error)


def test_switch_combinations_of_experiment_two():
    at = _fresh_app()
    for block in ("ein Block je Schicht", "eine geteilte Schicht"):
        for cost in ("gleich", "ungleich"):
            for exact in ("mindestens (≥)", "genau (=)"):
                at.radio(key="e2_block").set_value(block)
                at.radio(key="e2_cost").set_value(cost)
                at.radio(key="e2_exact").set_value(exact).run(timeout=TIMEOUT)
                _ok(at, (block, cost, exact))


def test_series_button_and_relabel():
    at = _fresh_app()
    at.radio(key="e5_t").set_value(8)
    at.radio(key="e5_dmax").set_value(1).run(timeout=TIMEOUT)
    at.button(key="series_button").click().run(timeout=TIMEOUT)
    _ok(at, "serie")
    assert any("In dieser Serie 7 von 2000" in x.value for x in [*at.info, *at.warning, *at.success])
    at.button(key="relabel_button").click().run(timeout=TIMEOUT)
    _ok(at, "umnummerieren")


def test_interval_tab_and_network_tab():
    at = _fresh_app()
    at.multiselect(key="tab_rows").set_value([]).run(timeout=TIMEOUT)
    _ok(at)
    at.multiselect(key="tab_rows").set_value(list(range(7))).run(timeout=TIMEOUT)
    _ok(at)
    assert not [e for e in at.error]
    for seed in (2, 3, 4):
        at.number_input(key="net_seed").set_value(seed).run(timeout=TIMEOUT)
        _ok(at, seed)


def test_named_methods_are_explained_on_the_page():
    at = _fresh_app()
    text = " ".join(str(t.value) for t in at.table)
    for word in ("Wert runden", "Summenregel", "Lösung blind aufrunden", "aufrunden und streichen", "1. Struktur", "2. ungerader Kreis",
                 "3. Determinanten", "4. Ghouila-Houri"):
        assert word in text or any(word in str(df.value) for df in at.table), word
