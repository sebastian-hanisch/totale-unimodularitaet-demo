"""Totale Unimodularität und drei Arten zu runden - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import tum_constants as C
import tum_core
import tum_evaluation as ev
import tum_examples as E
import tum_instances as I
import tum_koenig
import tum_layout
import tum_pdf_export
import tum_presets as P
import tum_rng
import tum_struktur
import tum_tables
import tum_tu
import tum_visualization as V

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

TITLE = "Totale Unimodularität und drei Arten zu runden"
GITHUB = "https://github.com/sebastian-hanisch/"

st.set_page_config(page_title=f"{TITLE} – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _analysis(settings):
    return ev.analyse(settings)


@st.cache_data(show_spinner=False)
def _tu(shape, data):
    return tum_tu.tu_test(np.frombuffer(data, dtype=np.int64).reshape(shape))


@st.cache_data(show_spinner=False)
def _example(name_index):
    block, equal, exact, i = name_index
    ex = E.BY_SWITCH[(block, equal, exact)][i]
    return ev.analyse_instance(ex.instance())


@st.cache_data(show_spinner=False)
def _series(t, dmax, first_seed):
    return ev.run_series(I.matrix_for("geteilt", t, 2), dmax, 2000, first_seed)


@st.cache_data(show_spinner=False)
def _koenig(n, edges):
    return tum_koenig.solve_koenig(n, edges)


def tu_result(M):
    return _tu(M.shape, np.ascontiguousarray(M, dtype=np.int64).tobytes())


def show(verdict):
    kind, text = verdict
    getattr(st, kind)(text)


def int_or_dash(x, j):
    return "–" if x is None else str(int(round(float(x[j]))))


def light_table(facts):
    icon = {"bewiesen": "✅ bewiesen", "nicht bewiesen": "❌ nicht bewiesen", "nicht nötig": "➖ nicht nötig", "offen": "❔ offen"}
    st.table(pd.DataFrame([{"Aussage (für jeden ganzzahligen Bedarf)": x.name, "Stand": icon[x.state], "Grund": x.reason}
                           for x in ev.lights(facts)]).set_index("Aussage (für jeden ganzzahligen Bedarf)"))


def branch_table(a):
    rows = []
    for br in a.rounding.branches:
        rows.append({"Summe der Schichten": str(br.total),
                     "LP-Wert mit dieser Summe": "unzulässig" if br.value is None else ev.fmt_number(br.value),
                     "Ecke": "–" if br.value is None else ("ganzzahlig" if br.integral else "gebrochen")})
    return pd.DataFrame(rows)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in tum_layout.py).
st.html(tum_layout.kopf_css(tum_layout.dunkles_design()))
with st.container(key="kopf"):
    st.title(f"🧮 {TITLE}")
st.markdown(
    f"""
Ein Schichtplan verlangt je Periode eine Mindestbesetzung. Die **LP-Relaxierung** ist schnell gelöst, kann aber gebrochene Schichtzahlen liefern. Wann genügt dann **Runden**, und welches Runden? Das hängt an der Struktur der Matrix: Ist sie **total unimodular**, sind für jeden ganzzahligen Bedarf alle Ecken ganzzahlig. Ohne diese Garantie kommt es auf Blockform, Kosten und das Zeichen ≥ oder = an. Die [Schichtplanungs-Demo]({GITHUB}shift-demo) zeigt, was totale Unimodularität ist; hier geht es um die **drei Rundungen**, ihre **Voraussetzungen** und einen **Test mit Zeugen**.

Weiter unten: die Experimente **1 bis 5**, vier Reiter **Wo totale Unimodularität herkommt**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/wann-runden-genuegt-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Schichtplan verlangt, dass in jedem Zeitabschnitt genug Leute da sind. Ein schnelles Rechenverfahren, das Bruchteile erlaubt, antwortet dann manchmal mit gebrochenen Schichtzahlen. Die Demo zeigt verschiedene Arten zu runden: nur die Gesamtzahl, die Gesamtzahl festhalten und neu rechnen, oder jede Schicht einzeln.

Ob das gelingt, hängt davon ab, wie die Schichten gebaut sind, ob sie gleich viel kosten und ob mehr Leute als nötig erlaubt sind. Manche Bauarten garantieren ganze Antworten für jeden ganzzahligen Bedarf. Fehlt diese Garantie, heißt das noch nicht, dass Ihr Plan betroffen ist.

Außerdem sehen Sie eine Falle: Viele zufällige Versuche ohne Fehlfall beweisen nicht, dass es keinen gibt.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/wann-runden-genuegt-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert das Runden", expanded=True):
    st.markdown(
        """
**Die Aufgabe.** Jede Schicht deckt bestimmte Perioden; in der Matrix ist sie eine Spalte, jede Periode eine Zeile. Gesucht ist, wie oft jede Schicht besetzt wird, sodass jede Periode **mindestens** (oder bei exakter Besetzung **genau**) ihren Bedarf bekommt und die Kosten klein sind. Perioden und Schichten sind ab 0 nummeriert, alle Bedarfe sind ausgedacht.

1. **LP-Relaxierung:** Schichtzahlen dürfen gebrochen sein. Der Löser (HiGHS, dualer Simplex) liefert eine optimale **Ecke**; bei mehreren Optima hängt es am Löser, welche.
2. **Runden:** Es gibt drei Arten zu runden: den Wert (liefert nur eine Zahl, keine Lösung), die Summe und die Lösung, diese auf zwei Weisen (Tabelle).
3. **Prüfen:** Das ganzzahlige Optimum berechnet HiGHS-MILP als Referenz. Die App vergleicht die Antwort mit dem LP-Wert und den eigenen
   Rundungen und zeigt bei einem Widerspruch „nicht bestimmt“; einen unabhängigen Beweis der Optimalität hat sie nicht.
        """
    )
    demo = ev.analyse_instance(I.make_instance("gleich", 5, 3, C.DEFAULT_M, "eins", "eins", 1))
    r = demo.rounding
    chosen = lambda x: "Schichten " + ", ".join(str(j) for j, v in enumerate(x) for _ in range(int(v)))
    trace = [
        {"Weg": "Wert runden", "Was passiert": "Den LP-Wert aufrunden (auf ein Vielfaches der gemeinsamen Kosten). Das ist nur eine Zahl, keine Lösung.",
         "Beispiel: 3 von 5, Bedarf 1": f"LP-Wert {ev.lp_value_text(demo)}, aufgerundet {r.value_rounded} (Optimum {r.ip.value})"},
        {"Weg": "Summenregel", "Was passiert": "Die Summe T der LP-Lösung abrunden und aufrunden, je ein LP mit Summe = T; der billigere zulässige Zweig zählt, bei Gleichstand der ganzzahlige.",
         "Beispiel: 3 von 5, Bedarf 1": f"Summen {', '.join(str(b.total) + (' unzulässig' if b.value is None else ' ganzzahlig' if b.integral else ' gebrochen') for b in r.branches)}: {chosen(r.sum_rule.solution) if r.sum_rule.solution is not None else 'nur Schranke'}"},
        {"Weg": "Lösung blind aufrunden", "Was passiert": "Jede Schichtzahl einzeln aufrunden (bei ≥ immer zulässig).",
         "Beispiel: 3 von 5, Bedarf 1": f"x je Schicht {ev.lp_x_texts(demo)[0]}: aufgerundet {ev.cost_of(demo.inst.c, r.ceiled)} Schichten"},
        {"Weg": "aufrunden und streichen", "Was passiert": "Danach überzählige Schichten streichen: teuerste zuerst (bei Gleichstand die kleinste Nummer), solange die Deckung hält.",
         "Beispiel: 3 von 5, Bedarf 1": f"bleiben {ev.cost_of(demo.inst.c, r.pruned)}: {chosen(r.pruned)}"},
    ]
    st.table(pd.DataFrame(trace).set_index("Weg"))
    st.caption("Abrunden und kaufmännisches Runden der Lösung können unzulässig sein und werden hier nicht gezeigt.")

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

P.load_permalink_settings()
P.init_session_state_defaults()

with st.sidebar:
    P.sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Instanz")
    family = st.selectbox("Schichtmuster", list(C.FAMILY_LABELS), format_func=C.FAMILY_LABELS.get, key="family_select",
                          help="Welche Perioden eine Schicht deckt. Beim zyklischen Muster geht es nach der letzten Periode bei Periode 0 weiter.")
    values = {"family_select": family}
    if family not in I.FIXED_FAMILIES:
        P.seed_widget("t_slider")
        t = st.slider("Perioden t", *P.bounds("t_slider"), key="t_slider")
        P.keep("t_slider", t)
        values["t_slider"] = t
    else:
        t = I.FIXED_FAMILIES[family]
    k = C.DEFAULT_K
    if family == "gleich":
        P.seed_widget("k_slider")
        k = st.slider("Schichtlänge k (Perioden in Folge)", *P.bounds("k_slider"), key="k_slider",
                      help="Jede Schicht deckt k Perioden in Folge; an jeder Periode beginnt eine Schicht.")
        P.keep("k_slider", k)
        values["k_slider"] = k
        if k > t - 1:
            st.caption(f"Bei {t} Perioden ist die Länge auf {t - 1} begrenzt.")
    m = C.DEFAULT_M
    if family == "zufall":
        P.seed_widget("m_slider")
        m = st.slider("Zahl der Zufallsblöcke", *P.bounds("m_slider"), key="m_slider",
                      help="Start zufällig, Länge 1 bis t−1; deckt der Satz eine Periode nicht, wird er neu gezogen.")
        P.keep("m_slider", m)
        values["m_slider"] = m
    cost_key = "cost_length_select" if family in C.LENGTH_FAMILIES else "cost_basic_select"
    P.seed_widget(cost_key)
    cost_mode = st.selectbox("Kosten je Schicht", C.COST_LENGTH if family in C.LENGTH_FAMILIES else C.COST_BASIC,
                             format_func=C.COST_LABELS.get, key=cost_key)
    P.keep(cost_key, cost_mode)
    values[cost_key] = cost_mode
    cost_text = ""
    if cost_mode == "hand":
        P.seed_widget("cost_text")
        cost_text = st.text_input("Kosten je Schicht (durch Komma getrennt)", key="cost_text", max_chars=C.TEXT_MAX,
                                  help=f"Ganze Zahlen {I.HAND_COST_MIN} bis {I.HAND_COST_MAX}, in der Reihenfolge der Schichten.")
        P.keep("cost_text", cost_text)
        values["cost_text"] = cost_text
    demand_mode = st.selectbox("Bedarf je Periode", C.DEMAND_MODES, format_func=C.DEMAND_LABELS.get, key="demand_select")
    values["demand_select"] = demand_mode
    demand_text = ""
    if demand_mode == "hand":
        P.seed_widget("demand_text")
        demand_text = st.text_input("Bedarf je Periode (durch Komma getrennt)", key="demand_text", max_chars=C.TEXT_MAX,
                                    help=f"Ganze Zahlen 0 bis {I.HAND_DEMAND_MAX}, eine je Periode ab Periode 0.")
        P.keep("demand_text", demand_text)
        values["demand_text"] = demand_text
    exact = st.toggle("Exakte Besetzung (= statt ≥)", key="exact_toggle", help="Jede Periode genau mit ihrem Bedarf besetzen.")
    values["exact_toggle"] = exact
    seed = C.DEFAULT_SEED
    if demand_mode == "zufall" or cost_mode == "zufall" or family == "zufall":
        P.seed_widget("seed_input")
        seed = st.number_input("Zufalls-Seed", *P.bounds("seed_input"), key="seed_input", step=1)
        P.keep("seed_input", seed)
        values["seed_input"] = seed
        st.button("🎲 Neue Zufallswerte", width="stretch", on_click=P.randomize_seed)

P.sync_query_params(values)

settings = ev.Settings(family=family, t=int(t), k=int(k), m=int(m), cost_mode=cost_mode, demand_mode=demand_mode, seed=int(seed),
                       cost_text=cost_text, demand_text=demand_text, exact=bool(exact))
a = _analysis(settings)
inst, r = a.inst, a.rounding

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis: das LP und seine Rundungen")
for note in inst.notes:
    st.warning(note)
st.caption(f"{inst.t} Perioden, {inst.n} Schichten, Bedarf je Periode: {', '.join(str(int(v)) for v in inst.b)}; "
           f"Besetzung {'genau' if inst.exact else 'mindestens'} gleich dem Bedarf.")
opt = r.ip.value if r.ip.status == "optimal" else None


def against_optimum(value):
    if value is None or opt is None:
        return None
    return "= Optimum" if value == opt else f"{value - opt:+d} zum Optimum"


m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("LP-Wert", ev.lp_value_text(a))
m2.metric("Ganzzahliges Optimum", ev.ip_text(r.ip), help="Laut HiGHS-MILP, gegen den LP-Wert und die eigenen Rundungen geprüft; kein unabhängiger Beweis der Optimalität.")
m3.metric("Wert-Rundung", "–" if r.value_rounded is None else str(r.value_rounded), delta=against_optimum(r.value_rounded), delta_color="off")
sum_cost = ev.cost_of(inst.c, r.sum_rule.solution)
m4.metric("Summenregel", str(sum_cost) if sum_cost is not None else ("nur Schranke" if r.sum_rule.bound is not None else "–"),
          delta=against_optimum(sum_cost), delta_color="off")
pruned_cost = ev.cost_of(inst.c, r.pruned)
m5.metric("Aufrunden + streichen", "–" if pruned_cost is None else str(pruned_cost), delta=against_optimum(pruned_cost), delta_color="off")
if a.certificate is not None:
    st.caption("Die Brüche zum LP sind mit Primal- und Duallösung in exakter Bruchrechnung nachgeprüft.")

labels = [f"S{j} (Kosten {int(inst.c[j])})" for j in range(inst.n)]
st.markdown("**Die Matrix als Schichtbalken** (jede Zeile ist eine Schicht, also eine Spalte der Matrix)")
st.plotly_chart(V.build_shifts(inst.M, labels), width="stretch", key="shift_chart")
if r.lp is not None:
    x_lp = ev.lp_x_texts(a)
    table = pd.DataFrame([{
        "Schicht": I.shift_label(inst.M, j), "Kosten": str(int(inst.c[j])), "LP-Lösung": x_lp[j],
        "Summenregel": int_or_dash(r.sum_rule.solution, j), "blind aufgerundet": int_or_dash(r.ceiled, j),
        "gestrichen": int_or_dash(r.pruned, j), "ganzzahliges Optimum": int_or_dash(r.ip.x, j)} for j in range(inst.n)])
    st.dataframe(table, width="stretch", hide_index=True)
    covers = {"LP-Lösung": inst.M @ r.lp.x}
    for name, x in (("Summenregel", r.sum_rule.solution), ("blind aufgerundet", r.ceiled), ("gestrichen", r.pruned),
                    ("ganzzahliges Optimum", r.ip.x)):
        if x is not None:
            covers[name] = inst.M @ x
    st.plotly_chart(V.build_coverage(inst.b, covers), width="stretch", key="coverage_chart")
    if r.ip.x is not None and not tum_core.check_cover(inst.M, inst.b, r.ip.x, inst.exact):
        st.error("Die ganzzahlige Lösung verletzt die Deckung; bitte diesen Fall melden.")

if st.button("📄 PDF-Bericht erstellen", key="pdf_button"):
    line = (f"Muster: {C.FAMILY_LABELS[family]}; Kosten: {C.COST_LABELS[cost_mode]}; Bedarf: {C.DEMAND_LABELS[demand_mode]}"
            + (f"; Zufalls-Seed {seed}" if "seed_input" in values else ""))
    st.session_state["pdf"] = (settings, tum_pdf_export.build_pdf(TITLE, line, a, ev.verdict_for(a)[1]))
if st.session_state.get("pdf", (None,))[0] == settings:
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][1], file_name="rundungen.pdf", mime="application/pdf", key="pdf_download")

st.markdown("---")

# --- Experiment 1 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1 · Kernfrage: Genügt Runden?")
st.markdown("Die Summenregel hält die Zahl der Schichten fest und löst das LP neu. Liefert sie **am Minimum** eine ganzzahlige Ecke, ist die Lösung bewiesen optimal: "
            "Der kleinste Zweigwert ist eine untere Schranke für jede ganzzahlige Lösung, weil der LP-Wert als Funktion der Summe konvex ist.")
if r.lp is not None:
    st.dataframe(branch_table(a), width="stretch", hide_index=True)
show(ev.verdict_for(a))

with st.expander("📊 Vorgerechnet: dieselben Rundungen auf 12 Instanzfamilien"):
    st.markdown(
        "Je Familie dieselben Zufalls-Seeds ab 1 (2 000 Instanzen, bei 24 Perioden 400), Bedarf je Periode 0 bis 10 aus SplitMix64. "
        "**Optimum über Wert-Rundung** zählt Instanzen, deren ganzzahliges Optimum über dem aufgerundeten LP-Wert liegt; diese Zahl hängt nicht am Löser. "
        "Spalten mit * zählen unter den Instanzen mit **gebrochener LP-Ecke** und hängen davon ab, welche optimale Ecke HiGHS liefert (dualer Simplex, scipy). "
        "„Zu teuer“ ist in Kosteneinheiten über dem Optimum angegeben. Die Zahlen sind eingefroren (tools/tum_make_tables.py).")
    st.dataframe(pd.DataFrame(tum_tables.family_rows()), width="stretch", hide_index=True)
    z = tum_tables.load()["zeilenform"]
    st.markdown(f"Zeilenform mit zufälligen Kosten (gleich lange Blöcke, {z['groessen']} Größen, {z['instanzen']} Instanzen): "
                f"Bei {z['ecke_gebrochen']} gebrochenen Ecken lieferte die Summenregel {z['summe_loest']}-mal die optimale Lösung.")

st.markdown("---")

# --- Experiment 2 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2 · Welche Voraussetzung wird gebraucht?")
st.markdown("**Für Ihre Instanz.** Die Ampeln gelten für **jeden** ganzzahligen Bedarf zu dieser Matrix und diesen Kosten, nicht nur für den aktuellen.")
light_table(a.facts)
show(ev.assumptions_for(a))

facts = a.facts
if facts.column_form and facts.equal_costs and not facts.exact and r.lp is not None:
    st.markdown("**Ein Block je Schicht und gleiche Kosten:** Dann lässt sich eine optimale ganzzahlige Lösung nach dem Beweis bauen (eigene Herleitung, siehe 📐).")
    if st.button("🧩 Lösung nach dem Beweis bauen", key="proof_button"):
        st.session_state["proof"] = settings
    if st.session_state.get("proof") == settings:
        order = list(facts.column_order) if not facts.as_numbered else list(range(inst.t))
        steps = tum_struktur.solve_by_proof(inst.M, inst.b, order)
        if not facts.as_numbered:
            st.markdown(f"Perioden zuerst umnummeriert, Reihenfolge {', '.join(map(str, order))}: Dann ist jede Schicht ein Block.")
        st.markdown(f"**Schritt 1:** Gleiche Schichten zusammenlegen ({inst.n} → {steps.merged.shape[1]}) und unter den LP-Optima (Wert {ev.fmt_number(steps.z)} Schichten) "
                    f"eines mit möglichst langen Schichten wählen. Danach liegt keine gebrochene Schicht echt in einer anderen gebrochenen: "
                    f"{'verletzt' if steps.nested_fraction else 'erfüllt'}.")
        st.markdown(f"**Schritt 2:** Die {len(steps.fractional)} gebrochenen Schichten nach ihrem Blockanfang ordnen. In dieser Reihenfolge hängen für jede Periode "
                    f"die deckenden zusammen (Zeilenform): {'erfüllt' if steps.row_form else 'verletzt'}.")
        st.markdown(f"**Schritt 3:** Die ganzen Werte festhalten, für die gebrochenen die Summe auf {steps.target} festsetzen und den Restbedarf neu lösen. "
                    f"Ecke ganzzahlig: {'ja' if steps.rest_integral else 'nein'}. Ergebnis: **{int(steps.solution.sum())} Schichten** (aufgerundeter LP-Wert {tum_core.round_value(steps.z)}).")
        if tum_core.check_cover(inst.M, inst.b, steps.solution):
            st.dataframe(pd.DataFrame([{"Schicht": I.shift_label(inst.M, j), "Besetzung": int(steps.solution[j])} for j in range(inst.n) if steps.solution[j]]),
                         hide_index=True)
        else:
            st.error("Die gebaute Lösung deckt den Bedarf nicht; bitte diesen Fall melden.")
        short = tum_struktur.one_sum_shortcut(inst.M, inst.b, r.lp.x)
        st.caption("Zum Vergleich die Abkürzung ohne Schritt 1 und 2 (nur die Summe der ersten LP-Ecke aufrunden und neu lösen): hier "
                   + ("liefert auch sie eine ganzzahlige Ecke." if short else "liefert sie eine gebrochene Ecke."))

st.markdown("**Schalter: Was passiert, wenn eine Voraussetzung fehlt?** Zu jeder Stellung ein festes Beispiel, das zeigt, was dort nicht mehr (oder nicht automatisch) gilt (konstruiert, keine typische Instanz).")
c1, c2, c3 = st.columns(3)
sw_block = c1.radio("Schichtstruktur", ["ein Block je Schicht", "eine geteilte Schicht"], key="e2_block") == "ein Block je Schicht"
sw_equal = c2.radio("Kosten", ["gleich", "ungleich"], key="e2_cost") == "gleich"
sw_exact = c3.radio("Besetzung", ["mindestens (≥)", "genau (=)"], key="e2_exact") == "genau (=)"
for i, ex in enumerate(E.BY_SWITCH[(sw_block, sw_equal, sw_exact)]):
    xa = _example((sw_block, sw_equal, sw_exact, i))
    st.markdown(f"**{ex.title}.** {ex.note}")
    st.caption(f"Kosten je Schicht: {', '.join(map(str, ex.costs))}; Bedarf je Periode: {', '.join(map(str, ex.demand))}; "
               f"LP-Wert {ev.lp_value_text(xa)}, aufgerundet {xa.rounding.value_rounded}, ganzzahlig "
               f"{ev.ip_text(xa.rounding.ip)}.")
    left, right = st.columns([1, 2])
    left.plotly_chart(V.build_shifts(xa.inst.M, [f"S{j} (Kosten {int(c)})" for j, c in enumerate(xa.inst.c)]), width="stretch", key=f"ex_chart_{i}")
    with right:
        st.dataframe(branch_table(xa), width="stretch", hide_index=True)
        light_table(xa.facts)
    show(ev.assumptions_for(xa))

with st.expander("📊 Vorgerechnet: der Satz, seine Gegenproben und die exakte Besetzung"):
    s = tum_tables.load()["satz"]
    o, u = s["ohne_obergrenzen"], s["mit_obergrenzen"]
    st.markdown(f"""
**Ein Block je Schicht, Kosten 1, ≥** (Zufallsblöcke, SplitMix64; eine Stichprobe ist kein Beweis, der Beweis steht unter 📐):

| Stichprobe | zulässige Instanzen | Optimum ≠ aufgerundeter LP-Wert | Verfahren aus dem Beweis falsch |
|---|---|---|---|
| ohne Obergrenzen (3 bis 12 Perioden, 2 bis 14 Schichten, Bedarf 0 bis 7) | {o['zulaessig']} | {o['verletzungen']} | {o['verfahren_falsch']} |
| mit Obergrenzen je Schicht (zwei Größenklassen) | {u['zulaessig']} | {u['verletzungen']} | {u['verfahren_falsch']} |

Ohne Obergrenzen lieferte die **Abkürzung** (nur die Summe der ersten LP-Ecke aufrunden und neu lösen) in {o['abkuerzung_gebrochen']} von {o['abkuerzung_faelle']} Fällen mit gebrochener Ecke wieder eine gebrochene Ecke (löserabhängig). Der Wert stimmt dort, die Lösung fehlt.

**Gegenproben mit gelockerter Voraussetzung** (4 bis 8 Perioden, 3 bis 8 Schichten, Bedarf 0 bis 3, zulässige Fälle):

| gelockert | Satz verletzt |
|---|---|
| Kosten 1 bis 3 je Schicht gezogen statt gleich (sind zufällig alle gleich, wird auf ihr Vielfaches aufgerundet) | {s['gegenprobe_kosten']['brechen']} von {s['gegenprobe_kosten']['zulaessig']} |
| exakte Besetzung statt ≥ | {s['gegenprobe_exakt']['brechen']} von {s['gegenprobe_exakt']['zulaessig']} |
| eine Schicht in mindestens zwei Blöcke geteilt | {s['gegenprobe_eine_geteilte']['brechen']} von {s['gegenprobe_eine_geteilte']['zulaessig']} |

Die letzte Zeile ist **kein** Zeichen, dass eine geteilte Schicht unschädlich wäre: Das Gegenbeispiel mit einer geteilten Schicht (Schalter „eine geteilte Schicht“) hat 6 Perioden und liegt in diesem Größenbereich.
""")
    ex_t = tum_tables.load()["exakt"]
    names = {"block5": "ein Block, 5 in Folge", "block3": "ein Block, 3 in Folge", "zwei": "Längen 3 und 5"}
    st.markdown("**Exakte Besetzung, 7 Perioden, alle 78 125 Bedarfe von 0 bis 4:**")
    st.dataframe(pd.DataFrame([{"Muster": names[key], "LP zulässig": ex_t[key]["lp_zulaessig"],
                                "davon gebrochene LP-Ecke *": ex_t[key]["gebrochen"],
                                "LP zulässig, ganzzahlig unzulässig": ex_t[key]["ganzzahlig_unzulaessig"]} for key in names]),
                 width="stretch", hide_index=True)
    st.caption("* Bei einer Länge ist die LP-Lösung eindeutig (die Matrix ist regulär); bei zwei Längen hängt „gebrochen“ vom Löser ab, "
               "und eine gebrochene Ecke heißt dort nicht „unzulässig“.")

st.markdown("---")

# --- Experiment 3 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3 · Ist die Matrix total unimodular? Der Test mit Zeugen")
st.markdown("**Total unimodular (TU):** Jede quadratische Teilmatrix hat Determinante 0, +1 oder −1. Ein **Zeuge** ist eine quadratische Teilmatrix mit anderer Determinante; er beweist „nicht TU“.")
with st.expander("Vier Stufen: was prüft welche?"):
    st.table(pd.DataFrame([
        {"Stufe": "1. Struktur", "Was passiert": "Sätze für ganze Klassen: Intervallmatrix (auch nach Umsortieren) und Inzidenzmatrix eines bipartiten Graphen sind TU.", "Kann sagen": "TU"},
        {"Stufe": "2. ungerader Kreis", "Was passiert": "Sucht eine k×k-Teilmatrix (k ungerade) mit genau zwei Einsen je Zeile und Spalte, die einen Kreis bilden (Determinante ±2).", "Kann sagen": "nicht TU (kein Fund beweist nichts)"},
        {"Stufe": "3. Determinanten", "Was passiert": f"Alle quadratischen Teilmatrizen der Größe nach, wenn es höchstens {format(tum_tu.DET_LIMIT, ',').replace(',', ' ')} sind (eine 12 × 12-Matrix liegt darunter).", "Kann sagen": "TU oder nicht TU"},
        {"Stufe": "4. Ghouila-Houri", "Was passiert": f"Lässt sich jede Zeilenmenge so mit Vorzeichen versehen, dass jede Spaltensumme −1, 0 oder 1 ist? Bis {tum_tu.GH_MAX} Zeilen (oder Spalten).", "Kann sagen": "TU oder nicht TU"},
    ]).set_index("Stufe"))
    st.caption("Stufe 3 und 4 sind vollständig, aber exponentiell. Eine Erkennung in polynomieller Zeit folgt aus Seymours Zerlegungssatz (so C. Chekuri, Vorlesungsskript CS 586); sie ist hier nicht gebaut.")

options = ["Matrix Ihrer Instanz", *E.TU_CHOICES, "eigene Spalten (bis 12 × 12)"]
choice = st.selectbox("Matrix", options, key="e3_matrix")
M3 = None
if choice == "Matrix Ihrer Instanz":
    M3 = inst.M
elif choice == "eigene Spalten (bis 12 × 12)":
    t_own = st.slider("Perioden (Zeilen)", 2, E.CUSTOM_MAX, 4, key="e3_periods")
    text = st.text_area("Je Zeile eine Schicht: ihre Perioden, durch Komma getrennt", E.CUSTOM_DEFAULT, key="e3_columns", max_chars=600)
    try:
        M3 = E.parse_custom(text, t_own)
    except ValueError as exc:
        st.error(f"Eingabe: {exc}.")
else:
    M3 = E.TU_CHOICES[choice]()

if M3 is not None:
    res = tu_result(M3)
    st.dataframe(pd.DataFrame([{"Stufe": a_, "Ergebnis": b_} for a_, b_ in res.log]), width="stretch", hide_index=True)
    show(ev.verdict_tu(res.status, res.method, res.reason, None if res.witness is None else len(res.witness.rows)))
    w = res.witness
    rows_w = () if w is None else w.rows
    cols_w = () if w is None else w.cols
    st.plotly_chart(V.build_matrix(M3, rows_w, cols_w), width="stretch", key="tu_matrix")
    if w is not None:
        st.markdown(f"**Zeuge:** Zeilen (Perioden) {', '.join(map(str, w.rows))}, Spalten (Schichten) {', '.join(map(str, w.cols))}, "
                    f"Determinante **{w.det}** (exakt mit ganzen Zahlen berechnet).")
        if len(w.rows) <= tum_tu.GH_MAX and tum_tu.signing(M3, w.rows) is None:
            st.caption("Dasselbe in der Sprache von Ghouila-Houri: Diese Zeilen lassen sich nicht so mit Vorzeichen versehen, dass jede Spaltensumme −1, 0 oder 1 ist.")
    if M3.shape[0] == M3.shape[1] and M3.shape[0] <= 25:
        st.caption(f"Determinante der ganzen Matrix: {tum_tu.bareiss_det(M3)}.")

st.markdown("---")

# --- Experiment 4 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4 · Aus dem Zeugen einen Bedarf mit Lücke bauen (konstruiert, keine typische Instanz)")
st.markdown("Hoffman und Kruskal: Ist eine ganzzahlige Matrix nicht TU, gibt es einen ganzzahligen Bedarf, bei dem das LP-Polyeder eine gebrochene Ecke hat. "
            "Aus dem Zeugen der 0/1-Matrix aus Experiment 3 lassen sich Bedarf **und** Kosten so bauen, dass diese Ecke das **einzige** Optimum ist.")
if M3 is None:
    st.info("Erst in Experiment 3 eine gültige Matrix wählen.")
elif res.status == "tu":
    show(ev.verdict_construction(lp_value=None, ip_status="", ip_value=None, blocks=False))
else:
    locked = res.witness is None or bool(np.any(M3 < 0))
    key4 = (M3.shape, M3.tobytes())
    if st.button("🔧 Bedarf und Kosten bauen", key="build_button", disabled=locked):
        st.session_state["built"] = key4
    if locked:
        st.caption("Gesperrt: Es gibt keinen quadratischen Zeugen (Ergebnis offen oder nur nach Ghouila-Houri).")
    elif st.session_state.get("built") == key4:
        con = tum_tu.witness_to_instance(M3, res.witness)
        ip4 = tum_core.solve_ip(M3, con.c, con.b)
        st.markdown(f"**Bedarf je Periode:** {', '.join(map(str, con.b.tolist()))}  \n**Kosten je Schicht:** {', '.join(map(str, con.c.tolist()))}")
        support = [f"S{j} = {ev.fmt_fraction(v)}" for j, v in enumerate(con.x) if v]
        st.markdown(f"**Einziges LP-Optimum:** {', '.join(support)}, alle übrigen 0; **LP-Wert {con.value}**. "
                    f"**Ganzzahliges Optimum:** {ev.ip_text(ip4)}.")
        st.markdown(f"**Zwei Zeilen Begründung:** Jede Spalte hat die Kosten c_j = ihre Spaltensumme über die Zeugenzeilen (außerhalb der Zeugenspalten plus 1). "
                    f"Also ist c·x = Summe der Deckungen in den Zeugenzeilen + Summe der x außerhalb, und das ist mindestens {con.value}. "
                    f"Gleichheit gibt es nur, wenn die Zeugenzeilen genau gedeckt sind und außerhalb alles 0 ist: dann ist x durch die Teilmatrix eindeutig, und es ist gebrochen. "
                    f"Jede ganzzahlige Lösung ist also teurer.")
        col_order, _ = tum_struktur.column_order(M3)
        show(ev.verdict_construction(lp_value=con.value, ip_status=ip4.status, ip_value=ip4.value, blocks=col_order is not None))

st.markdown("---")

# --- Experiment 5 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5 · Die Falle: „2 000 Zufallsbedarfe ohne Lücke, also gilt die Regel“")
st.markdown("Geteilte Schichten (**2 an, 1 Pause, 2 an**, an jeder Periode beginnend, Kosten 1). Gezählt wird, wie oft das ganzzahlige Optimum **über** dem aufgerundeten LP-Wert liegt: "
            "in Zufallsserien und, wo er gerechnet ist, im **vollständigen Kasten** aller Bedarfe aus 0 und 1.")
c1, c2, c3 = st.columns(3)
t5 = c1.radio("Perioden", [7, 8, 12, 18], index=2, key="e5_t", horizontal=True)
dmax5 = c2.radio("Bedarfsspanne der Serie", [1, 3, 10], index=2, format_func=lambda v: f"0 bis {v}", key="e5_dmax", horizontal=True)
start5 = c3.number_input("erster Zufalls-Seed der Serie", 1, C.SEED_MAX, 1, key="e5_seed", step=1)
if st.button("▶️ 2 000 Zufallsbedarfe prüfen (Abbruch spätestens nach 40 Sekunden)", key="series_button"):
    st.session_state["series"] = (t5, dmax5, int(start5))
if st.session_state.get("series") == (t5, dmax5, int(start5)):
    with st.spinner("Serie läuft: je Bedarf ein LP, bei gebrochener Ecke ein ganzzahliges Programm (Abbruch spätestens nach 40 Sekunden) …"):
        serie = _series(t5, dmax5, int(start5))
    if serie.checked < serie.requested:
        st.warning(f"Zeitgrenze erreicht: {serie.checked} von {serie.requested} Bedarfen geprüft.")
    if serie.first_fail is not None:
        st.caption("Erster gefundener Fehlfall: Bedarf " + ", ".join(map(str, serie.first_fail)) + ".")
    show(ev.verdict_series(fails=serie.fails, checked=serie.checked, undetermined=serie.undetermined, box=tum_tables.box_for(t5),
                           theorem=t5 == 7))

serien = tum_tables.load()["serien"]
rows5 = []
for tt in (7, 8, 9, 10, 11, 12, 14, 16, 18, 24):
    row = {"Perioden": str(tt)}
    for d in (1, 3, 10):
        e = serien.get(f"geteilt_{tt}_{d}")
        row[f"Zufall 0 bis {d}"] = "–" if e is None else f"{e['fehlfaelle']} von {e['bedarfe']}"
    for values in (2, 3):
        b = tum_tables.box_for(tt, values)
        row["Kasten 0/1" if values == 2 else "Kasten 0 bis 2"] = "nicht gerechnet" if b is None else f"{b[0]} von {b[1]}"
    rows5.append(row)
st.markdown("**Vorgerechnet** (Zufallsserien mit den Zufalls-Seeds ab 1; Kästen vollständig, das ganzzahlige Optimum dort durch dynamische Programmierung):")
st.dataframe(pd.DataFrame(rows5), width="stretch", hide_index=True)
b12 = tum_tables.load()["kaesten"]["geteilt_12_01"]
st.markdown(f"Bei **12 Perioden** hat der 0/1-Kasten genau {b12['fehlfaelle']} Fehlfall von {b12['bedarfe']}: „überall 1“ (LP {b12['kleinster']['lp']:g}, ganzzahlig {b12['kleinster']['ganzzahlig']}). "
            "Aus einer Nullserie allein sind ein Satz und ein blinder Fleck nicht zu unterscheiden. Bei **7 Perioden** ist die Null ein Satz:")
if st.button("🔁 7 Perioden umnummerieren", key="relabel_button"):
    st.session_state["relabel"] = True
if st.session_state.get("relabel"):
    M7 = I.matrix_for("geteilt", 7, 2)
    N7 = tum_struktur.relabel_rows(M7, tum_struktur.multiplier_relabel(7, 2))
    st.markdown("Periode p bekommt die Nummer 2·p mod 7. Dieselben Schichten, links vorher, rechts nachher; rechts ist jede Schicht ein Block aus 4 Perioden, und jeder solche Block kommt genau einmal vor.")
    left, right = st.columns(2)
    names7 = [f"S{j}" for j in range(7)]
    left.plotly_chart(V.build_shifts(M7, names7), width="stretch", key="relabel_before")
    right.plotly_chart(V.build_shifts(N7, names7), width="stretch", key="relabel_after")
    st.success("Nach Umnummerieren ein Block je Schicht und gleiche Kosten: Für jeden ganzzahligen Bedarf ist das Optimum der aufgerundete LP-Wert (Satz).")

st.markdown("---")

# --- Reiter ------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🧩 Wo totale Unimodularität herkommt: vier Reiter")
tab_k, tab_i, tab_n, tab_g = st.tabs(["König", "Intervallmatrix", "Netzwerkmatrix", "Gleichungsform"])
with tab_k:
    st.markdown("Die **Inzidenzmatrix** eines Graphen (Zeile je Knoten, Spalte je Kante) ist genau dann TU, wenn der Graph **bipartit** ist. "
                "Dann liefern die LPs zu größtem **Matching** und kleinster **Knotenüberdeckung** ganze Zahlen, und die Dualität gibt ν = τ (Satz von König).")
    for col, (name, n_nodes, edges) in zip(st.columns(2), (("Viereck (bipartit)", 4, E.SQUARE_EDGES), ("Dreieck", 3, E.TRIANGLE_EDGES))):
        with col:
            k_res = _koenig(n_nodes, edges)
            st.markdown(f"**{name}**")
            st.plotly_chart(V.build_graph(V.circle_positions(n_nodes), edges), width="stretch", key=f"koenig_{n_nodes}")
            show(ev.verdict_koenig(nu=k_res.nu, tau=k_res.tau, fractional=k_res.nu_lp))
            st.caption(f"LP-Werte: ν* = {ev.fmt_number(k_res.nu_lp)}, τ* = {ev.fmt_number(k_res.tau_lp)}. Test: "
                       f"{'TU' if k_res.tu.status == 'tu' else 'nicht TU, Determinante ' + str(k_res.tu.witness.det)}.")
    st.markdown(f"Was dem Matching-LP auf nicht bipartiten Graphen fehlt, zeigt die [Matching-Polytop-Demo]({GITHUB}matching-polytop-demo). "
                "Königs Satz für Kantenüberdeckungen (statt Knotenüberdeckungen) braucht zusätzlich: kein Knoten ohne Kante.")
with tab_i:
    st.markdown("**Intervallmatrix:** In jeder Spalte hängen die Einsen ohne Umlauf zusammen. Für jede Zeilenmenge funktioniert dann dieselbe Teilung: die gewählten Zeilen **abwechselnd** mit +1 und −1.")
    MI = I.matrix_for("intervall", 7, 2)
    chosen_rows = st.multiselect("Zeilen (Perioden) wählen", list(range(7)), default=[0, 2, 3, 5], key="tab_rows")
    st.plotly_chart(V.build_matrix(MI, sorted(chosen_rows), range(MI.shape[1])), width="stretch", key="interval_matrix")
    if chosen_rows:
        signs = np.array([1 if i % 2 == 0 else -1 for i in range(len(chosen_rows))])
        sums = signs @ MI[sorted(chosen_rows)]
        st.dataframe(pd.DataFrame([{"": "Spaltensumme mit abwechselnden Vorzeichen", **{f"S{j}": int(v) for j, v in enumerate(sums)}}]),
                     width="stretch", hide_index=True)
        if np.all(np.abs(sums) <= 1):
            st.success("Alle Spaltensummen sind −1, 0 oder 1: Diese Zeilenmenge ist teilbar. Das klappt bei jeder Zeilenmenge, also ist die Matrix nach Ghouila-Houri TU.")
        else:
            st.error("Eine Spaltensumme liegt außerhalb von −1 bis 1; bitte diesen Fall melden.")
    else:
        st.info("Mindestens eine Zeile wählen.")
with tab_n:
    st.markdown("**Netzwerkmatrix:** Zeilen sind die Bögen eines gerichteten Spannbaums, Spalten weitere Bögen auf denselben Knoten. Der Eintrag ist +1 oder −1, je nachdem ob der Baumweg des Bogens den Baumbogen vorwärts oder rückwärts durchläuft, sonst 0. "
                "Netzwerkmatrizen sind immer TU; Intervallmatrizen und gerichtete Inzidenzmatrizen sind Spezialfälle.")
    c1, c2, c3 = st.columns(3)
    nn = c1.slider("Knoten", 4, 7, 5, key="net_nodes")
    na = c2.slider("Bögen (Spalten)", 3, 7, 5, key="net_arcs")
    ns = c3.number_input("Zufalls-Seed", 1, C.SEED_MAX, 1, key="net_seed", step=1)
    parent, down, arcs = I.random_tree_arcs(tum_rng.SplitMix64(int(ns)), nn, na)
    MN = I.network_matrix(parent, down, arcs)
    tree = [(parent[v], v) if down[v] else (v, parent[v]) for v in range(1, nn)]
    left, right = st.columns(2)
    left.plotly_chart(V.build_graph(V.circle_positions(nn), tree + arcs, edge_labels=[f"B{i}" for i in range(nn - 1)] + [f"S{j}" for j in range(na)],
                                  directed=True, dashed=range(nn - 1, nn - 1 + na)), width="stretch", key="net_graph")
    right.plotly_chart(V.build_matrix(MN, row_prefix="B"), width="stretch", key="net_matrix")
    st.caption("Durchgezogen: Baumbögen B (Zeilen). Gestrichelt: die Bögen S (Spalten).")
    net = tu_result(MN)
    show(ev.verdict_tu(net.status, net.method, net.reason, None if net.witness is None else len(net.witness.rows)))
    st.markdown(f"Gerichtete Inzidenzmatrizen, wie sie in Flussmodellen stehen, sind ein Spezialfall; Flussmodelle zeigen die Demos [Netzwerksimplex]({GITHUB}netzwerksimplex-demo) und [Projektauswahl]({GITHUB}projektauswahl-demo). "
                f"Nicht TU heißt übrigens nicht automatisch gebrochen: Die [Mehrgüterfluss-Demo]({GITHUB}multicommodity-demo) hat gekoppelte Nebenbedingungen, die die Garantie nehmen, und zählt, wann das LP trotzdem ganzzahlig ist.")
with tab_g:
    st.markdown("Für die **Gleichungsform** M x = b, x ≥ 0 (M ganzzahlig mit vollem Zeilenrang) reicht eine schwächere Eigenschaft: Alle Ecken sind für **jedes** ganzzahlige b ganzzahlig "
                "genau dann, wenn M **unimodular** ist, also jede m×m-Unterdeterminante mit m = Zeilenzahl 0, +1 oder −1 ist. Kleinere Teilmatrizen sind dafür egal, denn die Ecken sind Basislösungen B⁻¹b mit m×m-Matrizen B.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Die Matrix ist total unimodular** | Für manche Bedarfe und Kosten hat das LP nur eine gebrochene Optimalecke (Experiment 4 baut sie). Ob Ihr Bedarf dazugehört, sagt der Test nicht. | – |
| **Ein zyklischer Block je Schicht** | Bei geteilten Schichten kann das Optimum über dem aufgerundeten LP-Wert liegen (6 Perioden: 2 gegen 3). Welche Ungleichungen dann fehlen, ist eine eigene Frage; bei Graphen und Matchings: | [Matching-Polytop]({GITHUB}matching-polytop-demo) |
| **Gleiche Kosten** | Der aufgerundete LP-Wert ist nur noch als untere Schranke garantiert (außer bei totaler Unimodularität). Mit Zeilenform hilft die Summenregel weiter. | – |
| **Mindestbesetzung (≥)** | Bei genauer Besetzung kann es ganzzahlig gar keine Lösung geben, obwohl das LP eine hat. | – |
| **Nur Deckung je Periode** | Zusätzliche Nebenbedingungen (Budget, Kopplung zwischen Tagen) können totale Unimodularität zerstören. Ruhezeiten, Qualifikationen und Fixkosten sind nicht modelliert. | [Schichtplanung]({GITHUB}shift-demo) (Fixkosten, Wochenregeln) |
| **Alle Ecken einer Instanz sollen bekannt sein** | Hier geht es um Garantien für jede rechte Seite, nicht um die Hülle einer einzelnen Instanz. | [Alle Ecken, alle Facetten]({GITHUB}ganzzahlige-ecken-demo) |
"""
)
st.markdown(
    "Die Bedarfe sind erfunden und je Periode unabhängig gezogen. Die Sätze gelten für die **Struktur der Matrix**, nicht für Schichtplanung allgemein."
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/wann-runden-genuegt-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind eine Matrix $M$ (welche Schicht deckt welche Periode), die Kosten $c$ je Schicht und der Bedarf $b$ je Periode. Gesucht ist, wie oft jede Schicht besetzt wird, in ganzen Zahlen, sodass jede Periode mindestens (oder genau) ihren Bedarf bekommt und die Kosten klein sind.

| Symbol | Bedeutung |
|---|---|
| $M$, $M_{ij}$ | Matrix mit Zeilen für die Perioden und Spalten für die Schichten; der Eintrag ist eins, wenn Schicht $j$ die Periode $i$ deckt |
| $t$, $n$ | Zahl der Perioden und Zahl der Schichten |
| $c$ | Kosten je Schicht |
| $b$, $b_i$ | Bedarf je Periode, in ganzen Zahlen |
| $x$, $x_j$ | wie oft jede Schicht besetzt wird; in der LP-Relaxierung auch gebrochen |
| $u$ | Obergrenzen je Schicht (ganzzahlig oder unbeschränkt) |
| $\mathbf{1}$ | Vektor aus lauter Einsen; $\mathbf{1}^\top x$ ist die Summe der Schichten |
| $T$, $T^\ast$ | fest vorgegebene ganze Summe der Schichten; $T^\ast$ ist die Summe einer LP-Optimallösung |
| $f(T)$ | kleinste Kosten des LP, wenn die Summe auf $T$ festgesetzt ist |
| $a$ | eine Zeile der Matrix, also die Schichten, die eine Periode decken |
| $z_{LP}$ | LP-Wert; bei Kosten eins je Schicht die gebrochene Zahl der Schichten |
| $R_+$, $R_-$ | die zwei Teile einer Zeilenmenge im Kriterium von Ghouila-Houri |
| $B$, $I$, $J$ | Zeugen-Teilmatrix mit ihren Zeilen $I$ und Spalten $J$ |
| $z$ | Nachkommateil einer gebrochenen Spalte der Inversen von $B$ |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/wann-runden-genuegt-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(r"**Aufgabe.** $M \in \{0,1\}^{t \times n}$ (Zeilen: Perioden, Spalten: Schichten), Kosten $c \in \mathbb{Z}_{\geq 1}^n$, Bedarf $b \in \mathbb{Z}_{\geq 0}^t$.")
    st.markdown(r"""
$$
\min\; c^\top x \quad \text{u. d. N.} \quad M x \geq b,\;\; x \geq 0,\;\; x \in \mathbb{Z}^n
$$
""")
    st.markdown(r"In der **LP-Relaxierung** entfällt $x \in \mathbb{Z}^n$; bei exakter Besetzung steht $Mx = b$.")
    st.markdown(r"""**Total unimodular** heißt: jede quadratische Teilmatrix $B$ von $M$ hat $\det B \in \{-1, 0, 1\}$. **Hoffman-Kruskal** (nach Schrijver, *A Course in Combinatorial Optimization*, Kor. 8.2a): Eine ganzzahlige Matrix $A$ ist genau dann TU, wenn für **jedes** ganzzahlige $b$ das Polyeder""")
    st.markdown(r"""
$$
\{\, x \geq 0 : A x \leq b \,\}
$$
""")
    st.markdown(r"""ganzzahlig ist (hier mit $A = -M$). Die Richtung „ganzzahlig für jedes $b$, also TU“ braucht $x \geq 0$ und alle ganzzahligen $b$. **Ghouila-Houri:** TU genau dann, wenn sich jede Zeilenmenge $R$ in $R_+$ und $R_-$ teilen lässt, sodass für jede Spalte gilt""")
    st.markdown(r"""
$$
\sum_{i \in R_+} M_{ij} - \sum_{i \in R_-} M_{ij} \in \{-1, 0, 1\}
$$
""")
    st.markdown(r"""**Zeilenform und Summenregel** (eigene Herleitung, nicht extern geprüft): Gibt es eine Reihenfolge der Schichten, in der für jede Periode die deckenden zyklisch zusammenhängen, dann ersetze man bei fester ganzzahliger Summe $\mathbf{1}^\top x = T$ jede umlaufende Zeile $a^\top x \geq b_i$ durch""")
    st.markdown(r"""
$$
(\mathbf{1} - a)^\top x \leq T - b_i
$$
""")
    st.markdown(r"""Dann sind alle Zeilen samt Summenzeile Intervalle, also TU: Jede Ecke mit Summe $T$ ist ganzzahlig. Die Wertfunktion""")
    st.markdown(r"""
$$
f(T) = \min \{\, c^\top x : M x \geq b,\; \mathbf{1}^\top x = T,\; x \geq 0 \,\}
$$
""")
    st.markdown(r"""ist konvex. Ist $T^\ast$ die Summe einer LP-Optimallösung, so ist das ganzzahlige Optimum $\min\{f(\lfloor T^\ast \rfloor), f(\lceil T^\ast \rceil)\}$ (nur zulässige Werte). Für $c = \mathbf{1}$ ist $f(T) = T$ und damit bei $\geq$ das Optimum $\lceil z_{LP} \rceil$. Für gleiche Besetzung $Mx = b$ gibt es eine ganzzahlige Lösung genau dann, wenn einer der beiden Zweige zulässig ist; nur dann ist das Optimum bei $c = \mathbf{1}$ gleich $\lceil z_{LP} \rceil$. Auch ohne Zeilenform ist der kleinste Zweigwert eine untere Schranke.""")
    st.markdown(r"""**Ein Block je Schicht, gleiche Kosten** (eigene Herleitung, nicht extern geprüft): Ist in einer Reihenfolge der Perioden jede Schicht ein zyklischer Block, sind die Kosten 1, $b$ ganzzahlig, $0 \leq x \leq u$ ($u$ ganzzahlig oder unbeschränkt) und das LP zulässig, dann gilt""")
    st.markdown(r"""
$$
\min \{\, \mathbf{1}^\top x : M x \geq b,\; 0 \leq x \leq u,\; x \in \mathbb{Z}^n \,\} = \lceil z_{LP} \rceil
$$
""")
    st.markdown(r"""*Beweis in vier Schritten.* (1) Gleiche Spalten zusammenlegen und unter den LP-Optima eines wählen, das $\sum_j |S_j|\, x_j$ maximiert ($|S_j|$: Länge der Schicht). (2) Läge eine Schicht $j$ mit $x_j > 0$ echt in einer Schicht $i$ mit $x_i < u_i$, könnte man $\varepsilon$ von $j$ nach $i$ schieben: Die Deckung sinkt nirgends, die Summe bleibt, das Zweitziel wächst. Also liegt keine Schicht mit gebrochenem Wert echt in einer anderen mit gebrochenem Wert. (3) Zyklische Blöcke, von denen keiner in einem anderen liegt, haben in der Reihenfolge ihrer Anfänge die Zeilenform: Enthält Block $j$ die Periode $p$ und beginnt Block $k$ nach $j$, spätestens bei $p$, dann enthält auch $k$ die Periode $p$, sonst läge $k$ echt in $j$. (4) Ganze Werte festhalten, für die gebrochenen die Summe auf ihr aufgerundetes $T$ festsetzen; das LP bleibt zulässig und hat nach der Zeilenform eine ganzzahlige Ecke. $\square$""")
    st.markdown(r"""**Bedarf aus einem Zeugen** (0/1-Matrix, Gedanke der Rückrichtung von Hoffman-Kruskal): $B$ = Zeugenteilmatrix mit Zeilen $I$, Spalten $J$, $|\det B| \geq 2$; dann hat $B^{-1}$ eine gebrochene Spalte, und $z$ sei deren Nachkommateil. Setze $b_I = Bz$, sonst $b = 0$, und $c_j = \sum_{i \in I} M_{ij}$, für $j \notin J$ plus 1. Dann gilt für jedes zulässige $x$""")
    st.markdown(r"""
$$
c^\top x = \sum_{i \in I} (Mx)_i + \sum_{j \notin J} x_j \;\geq\; \sum_{i \in I} b_i
$$
""")
    st.markdown(r"""mit Gleichheit nur für $x_J = z$ und $x = 0$ sonst: Das LP hat genau ein Optimum, und es ist gebrochen. Weil der LP-Wert $\sum_{i\in I} b_i$ ganzzahlig ist, ist jede ganzzahlige Lösung um mindestens 1 teurer.""")
    st.markdown(r"""**Literatur.** A. Schrijver, *A Course in Combinatorial Optimization* (offenes Skript, [dict.pdf](https://homepages.cwi.nl/~lex/files/dict.pdf)), Abschnitte 8.2 bis 8.4 (Hoffman-Kruskal, Inzidenz- und Intervallmatrizen, Netzwerkmatrizen als Aufgabe 8.19). C. Chekuri, Vorlesungsskript CS 586, Satz 5.5 (Ghouila-Houri und weitere Kriterien). Die Angaben zu Hoffman-Kruskal und Ghouila-Houri stützen sich auf diese beiden Skripte.""")  # lint-ok: dezimalpunkt (Abschnittsnummern)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Fehlende Ungleichungen: von Ecken bis Runden](https://sebastianhanisch.net/konzepte-polyeder.html)."
)
