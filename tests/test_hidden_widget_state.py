"""Ausblendbare Regler (KEPT): Permalink und Preset legen ihren Wert nur in KEPT ab, nie im Zustand des Reglers - sonst zeigt der Regler
später den Mindestwert, während die App mit dem gesetzten Wert rechnet (nur im echten Browser sichtbar, AppTest sieht es nicht; der
Zustand ist hier die prüfbare Invariante). Muster aus multicommodity-demo/tests/test_hidden_widget_state.py."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

MODULE = next(Path(__file__).resolve().parent.parent.glob("*_presets.py")).stem


def _load(module):
    import importlib

    import streamlit as st
    P = importlib.import_module(module)
    P.load_permalink_settings()
    st.session_state["stale"] = sorted(k for k in P.KEPT if k in st.session_state)
    st.session_state["kept"] = sorted(v for v in P.KEPT.values() if v in st.session_state)


def _preset(module, name):
    import importlib

    import streamlit as st
    P = importlib.import_module(module)
    P.apply_preset(name)
    st.session_state["stale"] = sorted(k for k in P.KEPT if k in st.session_state)
    st.session_state["kept"] = sorted(v for v in P.KEPT.values() if v in st.session_state)
    for key in P.KEPT:
        P.seed_widget(key)
    st.session_state["seeded"] = [st.session_state[k] == st.session_state[v] for k, v in P.KEPT.items()]


def test_permalink_writes_only_kept_for_hidden_widgets():
    import tum_presets as P
    at = AppTest.from_function(_load, args=(MODULE,))
    for state_key, spec in P.SETTING_SPECS.items():
        if state_key in P.KEPT:
            at.query_params[spec.url_param] = str(spec.default)
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert at.session_state["kept"] == sorted(P.KEPT.values())


@pytest.mark.parametrize("name", ["5 von 7", "Abrunden gewinnt", "Zwölf Perioden, überall 1", "Dreierring exakt"])
def test_preset_writes_only_kept_for_hidden_widgets_and_seed_widget_restores_them(name):
    import tum_presets as P
    at = AppTest.from_function(_preset, args=(MODULE, name))
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert at.session_state["kept"] == sorted(P.KEPT.values())
    assert all(at.session_state["seeded"])


def test_values_survive_hiding_and_showing_again():
    app = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app, default_timeout=300)
    at.run()
    at.sidebar.slider(key="t_slider").set_value(11).run()
    at.sidebar.selectbox(key="family_select").set_value("k4").run()
    assert not at.exception and not [s for s in at.sidebar.slider if s.key == "t_slider"]
    at.sidebar.selectbox(key="family_select").set_value("gleich").run()
    assert at.sidebar.slider(key="t_slider").value == 11 and at.sidebar.slider(key="k_slider").value == 5


def test_permalink_loads_a_hidden_value():
    app = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app, default_timeout=300)
    for key, value in {"familie": "zufall", "t": "9", "m": "7", "seed": "4", "bedarf": "zufall"}.items():
        at.query_params[key] = value
    at.run()
    assert not at.exception
    assert at.sidebar.slider(key="m_slider").value == 7 and at.sidebar.slider(key="t_slider").value == 9
    assert at.sidebar.number_input(key="seed_input").value == 4


def test_permalink_clamps_and_ignores_garbage():
    app = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app, default_timeout=300)
    for key, value in {"t": "999", "k": "x", "familie": "gibtesnicht", "genau": "vielleicht"}.items():
        at.query_params[key] = value
    at.run()
    assert not at.exception
    assert at.sidebar.slider(key="t_slider").value == 24 and at.sidebar.selectbox(key="family_select").value == "gleich"
