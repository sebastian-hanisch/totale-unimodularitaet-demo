"""PDF-Bericht zur aktuellen Instanz (fpdf2, Kernschrift: nur Latin-1)."""

from fpdf import FPDF

import tum_core
import tum_evaluation as ev
import tum_instances as I

REPLACEMENTS = {"–": "-", "—": "-", "≥": ">=", "≤": "<=", "≈": "ca. ", "„": '"', "“": '"', "”": '"', "’": "'", "⌈": "aufgerundet(",
                "⌉": ")", "→": "->", "≠": "!=", "∑": "Summe ", "Σ": "Summe ", "**": ""}


def latin1(text: str) -> str:
    """Zeichen außerhalb von Latin-1 ersetzen (die Kernschriften von fpdf2 kennen nur diesen Zeichensatz)."""
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    return text.encode("latin-1", "replace").decode("latin-1")


def build_pdf(title: str, settings_line: str, a: ev.Analysis, verdict: str) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def line(text, size=10, style="", height=5.5):
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(0, height, latin1(text), new_x="LMARGIN", new_y="NEXT")

    line(title, 14, "B", 8)
    line(settings_line)
    for note in a.inst.notes:
        line(note)
    line("Perioden und Schichten sind ab 0 nummeriert. Alle Bedarfe sind ausgedacht.")
    pdf.ln(2)
    line("Bedarf je Periode: " + ", ".join(str(int(v)) for v in a.inst.b))
    line(("Besetzung genau gleich dem Bedarf (=)" if a.inst.exact else "Besetzung mindestens gleich dem Bedarf (>=)"))
    pdf.ln(2)
    r = a.rounding
    line("Ergebnis", 12, "B", 7)
    line(f"LP-Wert: {ev.lp_value_text(a)}")
    if r.value_rounded is not None:
        line(f"Wert-Rundung: {r.value_rounded}")
    line("Ganzzahliges Optimum: " + ev.ip_text(r.ip))
    for br in r.branches:
        value = "unzulässig" if br.value is None else f"{ev.fmt_number(br.value)} ({'ganzzahlige' if br.integral else 'gebrochene'} Ecke)"
        line(f"Summe der Schichten = {br.total}: {value}")
    line(verdict)
    pdf.ln(2)
    line("Schichten", 12, "B", 7)
    x_lp = ev.lp_x_texts(a)
    for j in range(a.inst.n):
        parts = [f"{I.shift_label(a.inst.M, j)}", f"Kosten {int(a.inst.c[j])}"]
        if x_lp:
            parts.append(f"LP {x_lp[j]}")
        for name, x in (("Summenregel", r.sum_rule.solution), ("blind", r.ceiled), ("gestrichen", r.pruned), ("Optimum", r.ip.x)):
            if x is not None:
                parts.append(f"{name} {int(round(float(x[j])))}")
        line("   ".join(parts), 9, "", 5)
    pdf.ln(2)
    line(f"Gebrochen heißt: mehr als {tum_core.TOL:g} von einer ganzen Zahl entfernt. Bei mehreren Optima hängt die LP-Ecke vom Löser ab.", 8)
    return bytes(pdf.output())
