"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Hervorhebung als reine Funktion."""

import pytest

import tum_constants as C
import tum_evaluation as ev
import tum_instances as I
import tum_presets as P


def values_of(name):
    return {P.PRESET_KEYS[k]: v for k, v in C.PRESETS[name].items()}


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_bounds_and_castable():
    for name in C.PRESETS:
        for state_key, value in values_of(name).items():
            spec = P.SETTING_SPECS[state_key]
            assert spec.caster(value) == value, (name, state_key)
            if spec.lo is not None:
                assert spec.lo <= value <= spec.hi, (name, state_key)


def test_preset_hand_vectors_fit_the_instance():
    for name in C.PRESETS:
        v = values_of(name)
        cost = v["cost_length_select" if v["family_select"] in C.LENGTH_FAMILIES else "cost_basic_select"]
        inst = I.make_instance(v["family_select"], v["t_slider"], v["k_slider"], v["m_slider"], cost, v["demand_select"], v["seed_input"],
                               v["cost_text"], v["demand_text"], v["exact_toggle"])
        assert inst.notes == (), name


def test_first_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    assert values_of(first) == {k: s.default for k, s in P.SETTING_SPECS.items()}
    v = values_of(first)
    assert ev.Settings() == ev.Settings(family=v["family_select"], t=v["t_slider"], k=v["k_slider"], m=v["m_slider"],
                                        cost_mode=v["cost_basic_select"], demand_mode=v["demand_select"], seed=v["seed_input"],
                                        cost_text=v["cost_text"], demand_text=v["demand_text"], exact=v["exact_toggle"])


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_each_preset_is_recognised_and_presets_do_not_collide(name):
    assert P.matching_preset(values_of(name)) == name


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_changing_any_visible_setting_removes_the_highlight(name):
    values = values_of(name)
    for state_key in P.relevant_settings(values):
        spec = P.SETTING_SPECS[state_key]
        changed = dict(values)
        old = changed[state_key]
        if isinstance(old, bool):
            changed[state_key] = not old
        elif spec.lo is not None:
            changed[state_key] = spec.hi if old != spec.hi else spec.lo
        elif state_key.endswith("_text"):
            changed[state_key] = old + ",1"
        else:
            options = {"family_select": list(C.FAMILY_LABELS), "demand_select": list(C.DEMAND_MODES),
                       "cost_basic_select": list(C.COST_BASIC), "cost_length_select": list(C.COST_LENGTH)}[state_key]
            changed[state_key] = next(o for o in options if o != old)
        assert P.matching_preset(changed) != name, state_key


def test_hidden_settings_do_not_matter():
    values = values_of("Dreierring exakt")
    values["t_slider"], values["k_slider"], values["seed_input"] = 19, 2, 999
    assert P.matching_preset(values) == "Dreierring exakt"


def test_relevant_settings_follow_the_choices():
    base = values_of("5 von 7")
    assert {"t_slider", "k_slider", "cost_basic_select", "demand_text"} <= P.relevant_settings(base)
    assert "seed_input" not in P.relevant_settings(base)
    v = dict(base, family_select="zufall", demand_select="eins")
    assert {"m_slider", "seed_input"} <= P.relevant_settings(v) and "k_slider" not in P.relevant_settings(v)
    v = dict(base, family_select="zwei", cost_length_select="hand")
    assert {"cost_length_select", "cost_text"} <= P.relevant_settings(v) and "cost_basic_select" not in P.relevant_settings(v)
