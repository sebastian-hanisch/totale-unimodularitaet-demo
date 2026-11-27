"""Permalink (Begrenzen), Presets, ausblendbare Regler und Zufalls-Seed-Button."""

import random
from dataclasses import dataclass
from typing import Callable, Optional

import streamlit as st

import tum_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: Optional[float] = None
    hi: Optional[float] = None


def _choice(options):
    def cast(value):
        value = str(value)
        if value not in options:
            raise ValueError(value)
        return value
    return cast


def _text(value):
    return str(value)[: C.TEXT_MAX]


def _flag(value):
    if isinstance(value, bool):
        return value
    text = str(value).lower()
    if text in ("1", "true", "ja"):
        return True
    if text in ("0", "false", "nein"):
        return False
    raise ValueError(value)


_P = C.PRESETS[next(iter(C.PRESETS))]
SETTING_SPECS = {
    "family_select": SettingSpec("familie", _choice(tuple(C.FAMILY_LABELS)), _P["family"]),
    "t_slider": SettingSpec("t", int, _P["t"], C.T_MIN, C.T_MAX),
    "k_slider": SettingSpec("k", int, _P["k"], C.K_MIN, C.K_MAX),
    "m_slider": SettingSpec("m", int, _P["m"], C.M_MIN, C.M_MAX),
    "cost_basic_select": SettingSpec("kosten", _choice(C.COST_BASIC), _P["cost_basic"]),
    "cost_length_select": SettingSpec("kostenl", _choice(C.COST_LENGTH), _P["cost_length"]),
    "cost_text": SettingSpec("c", _text, _P["cost_text"]),
    "demand_select": SettingSpec("bedarf", _choice(C.DEMAND_MODES), _P["demand"]),
    "demand_text": SettingSpec("b", _text, _P["demand_text"]),
    "seed_input": SettingSpec("seed", int, _P["seed"], 0, C.SEED_MAX),
    "exact_toggle": SettingSpec("genau", _flag, _P["exact"]),
}
PRESET_KEYS = {"family": "family_select", "t": "t_slider", "k": "k_slider", "m": "m_slider", "cost_basic": "cost_basic_select",
               "cost_length": "cost_length_select", "cost_text": "cost_text", "demand": "demand_select", "demand_text": "demand_text",
               "seed": "seed_input", "exact": "exact_toggle"}
# Regler, die je nach Wahl ausgeblendet sind: Streamlit löscht ihren Zustand, sobald sie nicht gezeichnet werden; der zuletzt gewählte Wert bleibt hier.
KEPT = {key: f"_kept_{key}" for key in ("t_slider", "k_slider", "m_slider", "cost_basic_select", "cost_length_select", "cost_text",
                                        "demand_text", "seed_input")}


def current(state_key, state=None):
    """Aktueller Wert eines Reglers: Widget-Zustand, sonst der behaltene Wert, sonst der Standard."""
    state = st.session_state if state is None else state
    if state_key in state:
        return state[state_key]
    return state.get(KEPT.get(state_key, state_key), SETTING_SPECS[state_key].default)


def init_session_state_defaults():
    """Standardwerte nur für Regler, die in jedem Lauf gezeichnet werden; ausblendbare bekommen ihren Wert erst direkt vor dem Zeichnen."""
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def seed_widget(state_key):
    """Vor dem Zeichnen eines ausblendbaren Reglers: fehlt sein Zustand, kommt der zuletzt gewählte (oder der Standard-) Wert."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)


def keep(state_key, value):
    """Nach dem Zeichnen: den Wert für spätere Läufe ohne den Regler merken."""
    st.session_state[KEPT[state_key]] = value


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[KEPT.get(state_key, state_key)] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            if isinstance(value, bool):
                value = int(value)
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        value = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)
        if state_key in KEPT:
            st.session_state[KEPT[state_key]] = value
            st.session_state.pop(state_key, None)                    # der Regler nimmt den Wert aus KEPT, sobald er gezeichnet wird
        else:
            st.session_state[state_key] = value


def relevant_settings(values: dict) -> set[str]:
    """Die Regler, die bei diesen Werten gezeichnet werden (die übrigen sind ausgeblendet und ohne Wirkung)."""
    family = values["family_select"]
    out = {"family_select", "demand_select", "exact_toggle"}
    if family not in ("dreierring", "k4", "k4eins"):
        out.add("t_slider")
    if family == "gleich":
        out.add("k_slider")
    if family == "zufall":
        out.add("m_slider")
    cost_key = "cost_length_select" if family in C.LENGTH_FAMILIES else "cost_basic_select"
    out.add(cost_key)
    if values[cost_key] == "hand":
        out.add("cost_text")
    if values["demand_select"] == "hand":
        out.add("demand_text")
    if values["demand_select"] == "zufall" or values[cost_key] == "zufall" or family == "zufall":
        out.add("seed_input")
    return out


def matching_preset(values: dict) -> str | None:
    """Name des Presets, dessen Werte in allen gerade wirksamen Reglern mit `values` übereinstimmen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    relevant = relevant_settings(values)
    for name, preset in C.PRESETS.items():
        if all(values[state_key] == preset.get(preset_key_of[state_key], SETTING_SPECS[state_key].default) for state_key in relevant):
            return name
    return None


def aktives_preset():
    return matching_preset({state_key: current(state_key) for state_key in SETTING_SPECS})


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
    st.session_state[KEPT["seed_input"]] = st.session_state["seed_input"]
