"""PDF-Bericht: entsteht für jedes Preset, nur Latin-1."""

import pytest

import tum_constants as C
import tum_evaluation as ev
import tum_pdf_export as pdf


def test_latin1_replaces_symbols():
    out = pdf.latin1("a – b ≥ c ⌈d⌉ „e“ ≈1 · ü ß €")
    out.encode("latin-1")
    assert ">=" in out and "ca. 1" in out and "·" in out and "ü ß" in out and "aufgerundet(d)" in out


@pytest.mark.parametrize("settings", [ev.Settings(), ev.Settings(family="dreierring", demand_mode="eins", exact=True),
                                      ev.Settings(family="zwei", t=24, cost_mode="laenge", demand_mode="zufall"),
                                      ev.Settings(family="k4eins", demand_mode="eins")])
def test_pdf_bytes(settings):
    a = ev.analyse(settings)
    data = pdf.build_pdf("Totale Unimodularität und drei Arten zu runden", "Muster: Test; Bedarf: von Hand – ≥", a, ev.verdict_for(a)[1])
    assert data.startswith(b"%PDF") and len(data) > 1000
