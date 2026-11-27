"""Kopierte Module stimmen mit ihrer Quelle überein (übersprungen, wenn die Quelle nicht neben dem Repo liegt)."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PROJEKTE = ROOT.parent


def _lines(path):
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n").split("\n")


def _vergleich(kopie, quelle, kopfzeilen):
    if not quelle.exists():
        pytest.skip(f"Quelle {quelle.name} liegt nicht neben dem Repo")
    assert _lines(kopie)[kopfzeilen:] == _lines(quelle)


def test_zufallsgenerator_ist_die_vorlage():
    kopie = ROOT / "tum_rng.py"
    assert "tools/templates/rng_splitmix64_exact.py" in _lines(kopie)[0]
    _vergleich(kopie, PROJEKTE / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py", 1)


def test_modul_frisch_ist_die_vorlage():
    _vergleich(ROOT / "modul_frisch.py", PROJEKTE / "taktik-muster-demo" / "modul_frisch.py", 0)


def test_splitmix_bekannte_werte():
    """Erste Ausgaben von SplitMix64 mit Zustand 0 (bekannte Referenzfolge der Konstanten)."""
    import tum_rng

    rng = tum_rng.SplitMix64(0)
    assert [rng.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
