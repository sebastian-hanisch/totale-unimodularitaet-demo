"""Konstanten: Regler-Grenzen, Beschriftungen, Farben und Presets."""

# Periodenzahl t und Blocklänge k. Rechenaufwand am Maximum (24 Perioden, Längen 3 und 5: 48 Schichten): ein LP, ein ganzzahliges
# Programm, zwei Summen-LPs; dazu der TU-Test (Kreissuche; die vollständigen Stufen laufen nur bis zu ihren Größengrenzen).
T_MIN, T_MAX, DEFAULT_T = 5, 24, 7
K_MIN, K_MAX, DEFAULT_K = 1, 8, 5
M_MIN, M_MAX, DEFAULT_M = 3, 20, 10          # Zahl der Zufallsblöcke
SEED_MAX, DEFAULT_SEED = 999999, 1
TEXT_MAX = 300                                # Zeichen je Handeingabe

FAMILY_LABELS = {
    "gleich": "ein Block je Schicht, alle gleich lang",
    "zwei": "ein Block je Schicht, Längen 3 und 5",
    "intervall": "Längen 3 und 5 ohne Umlauf (linearer Tag)",
    "zufall": "zufällige Blöcke (zyklisch)",
    "geteilt": "geteilt: 2 an, 1 Pause, 2 an",
    "dreierring": "Dreierring (3 Perioden, je 2 gedeckt)",
    "k4": "K4-Muster (zwei geteilte Schichten)",
    "k4eins": "K4-Muster mit einer geteilten Schicht",
}
LENGTH_FAMILIES = ("zwei", "intervall")
COST_BASIC = ("eins", "zufall", "hand")
COST_LENGTH = ("eins", "laenge", "zufall", "hand")
COST_LABELS = {"eins": "gleich (jede Schicht 1)", "laenge": "nach Länge (3 Perioden: 3, länger: 4)", "zufall": "zufällig 1 bis 9",
               "hand": "von Hand"}
DEMAND_MODES = ("zufall", "eins", "hand")
DEMAND_LABELS = {"zufall": "zufällig 0 bis 10", "eins": "1 in jeder Periode", "hand": "von Hand"}

COLOR_COVER = "#2F6B65"
COLOR_EMPTY = "#eef1f1"
COLOR_DEMAND = "rgba(150,150,150,0.55)"
COLOR_WITNESS = "#d9822b"
SOLUTION_COLORS = {"LP-Lösung": "#4c78a8", "Summenregel": "#2F6B65", "blind aufgerundet": "#c44e52",
                   "gestrichen": "#d9822b", "ganzzahliges Optimum": "#222222"}

# Werte, die ein Preset nicht nennt, stehen auf den Standardwerten (SETTING_SPECS in tum_presets).
_BASE = {"family": "gleich", "t": DEFAULT_T, "k": DEFAULT_K, "m": DEFAULT_M, "cost_basic": "eins", "cost_length": "eins",
         "demand": "hand", "demand_text": "3,3,3,3,3,2,2", "cost_text": "", "seed": DEFAULT_SEED, "exact": False}


def _preset(**changes):
    return {**_BASE, **changes}


PRESETS = {
    "5 von 7": _preset(),
    "Abrunden gewinnt": _preset(t=5, k=4, cost_basic="hand", cost_text="2,3,3,3,4", demand_text="2,1,2,0,2"),
    "Eine geteilte Schicht": _preset(family="k4eins", demand="eins"),
    "Zwölf Perioden, überall 1": _preset(family="geteilt", t=12, demand="eins"),
    "Geteilt auf 7: nur umnummeriert": _preset(family="geteilt", t=7, demand="eins"),
    "Dreierring exakt": _preset(family="dreierring", demand="eins", exact=True),
}
PRESET_HELP = {
    "5 von 7": "Jede Schicht deckt 5 von 7 Perioden in Folge (2 frei), Bedarf 3, 3, 3, 3, 3, 2, 2: Das LP will 19/5 Schichten.",
    "Abrunden gewinnt": "4 von 5 mit ungleichen Kosten: Von den zwei Summen der Summenregel gewinnt die abgerundete.",
    "Eine geteilte Schicht": "6 Perioden, drei Schichten sind ein Block, eine ist geteilt, Bedarf 1: aufgerundet 2, ganzzahlig 3.",
    "Zwölf Perioden, überall 1": "Geteilte Schichten (2 an, 1 Pause, 2 an) auf 12 Perioden, Bedarf 1: LP 3, ganzzahlig 4.",
    "Geteilt auf 7: nur umnummeriert": "Auf 7 Perioden ist dasselbe geteilte Muster ein umnummerierter Viererblock.",
    "Dreierring exakt": "Jede Periode genau einmal besetzt: Das LP ist zulässig, ganzzahlig gibt es keine Lösung.",
}
