"""Lädt die vorgerechneten Messreihen (tum_tabellen.json, erzeugt von tools/tum_make_tables.py)."""

import json
from functools import lru_cache
from pathlib import Path

TABLE_FILE = Path(__file__).resolve().parent / "tum_tabellen.json"


@lru_cache(maxsize=1)
def load() -> dict:
    return json.loads(TABLE_FILE.read_text(encoding="utf-8"))


def box_for(t: int, values: int = 2) -> tuple[int, int] | None:
    """(Fehlfälle, Zahl der Bedarfe) im vollständigen Kasten 0..values-1 des geteilten Musters, oder None (nicht gerechnet)."""
    entry = load()["kaesten"].get(f"geteilt_{t}_0{values - 1}")
    return None if entry is None else (entry["fehlfaelle"], entry["bedarfe"])


def family_rows() -> list[dict]:
    """Zeilen der Tabelle zu den drei Rundungen, in fester Reihenfolge. Zahlen ab „gebrochene Ecke“ hängen vom Löser ab."""
    data = load()["familien"]
    order = ("intervall", "block5", "block3_kosten", "block5_kosten", "zwei", "zwei_kosten", "zufall", "zufall_kosten", "geteilt7",
             "geteilt12", "geteilt24", "k4")
    rows = []
    for key in order:
        d = data[key]
        frac = d["ecke_gebrochen"]
        share = lambda name: "–" if not frac else f"{d[name]} von {frac}"
        spread = lambda name: "–" if not frac else f"{d[name + '_optimal']} von {frac} (Median {d[name + '_median']:g}, höchstens {d[name + '_max']})"
        rows.append({
            "Familie": d["label"],
            "Instanzen": d["instanzen"],
            "Optimum über Wert-Rundung": d["optimum_ueber_rundung"],
            "gebrochene LP-Ecke *": frac,
            "Wert-Rundung trifft *": share("wert_trifft"),
            "Summenregel liefert die Lösung *": share("summe_loest"),
            "blind aufgerundet optimal (zu teuer) *": spread("blind"),
            "gestrichen optimal (zu teuer) *": spread("gestrichen"),
        })
    return rows
