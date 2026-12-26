# Totale Unimodularität und drei Arten zu runden – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-totale-unimodularitaet-demo.streamlit.app/)**

Teil der Konzepte-Reihe „Fehlende Ungleichungen: Polyedrische Kombinatorik erklärt“ für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Demo [Alle Ecken, alle Facetten](https://github.com/sebastian-hanisch/ganzzahlige-ecken-demo) fragt an einer Instanz, welche Ungleichungen fehlen. Hier ist die Frage umgekehrt: Wann garantiert die **Struktur der Matrix**, dass für **jeden** ganzzahligen Bedarf keine fehlt, und was bleibt, wenn sie das nicht tut? Danach folgt die Demo zum [Matching-Polytop](https://github.com/sebastian-hanisch/matching-polytop-demo): Der König-Reiter zeigt, warum das Matching-LP auf bipartiten Graphen ganze Zahlen liefert und auf dem Dreieck nicht.

Vehikel ist die Schichtüberdeckung: je Periode ein Mindestbedarf, jede Schicht deckt eine Menge von Perioden. Was totale Unimodularität ist, warum zusammenhängende Schichten ohne Umlauf sie haben und wie Fixkosten und Wochenregeln wirken, zeigt die [Schichtplanungs-Demo](https://github.com/sebastian-hanisch/shift-demo) ausführlich; hier wird es nur kurz aufgegriffen. Hier geht es um die **drei Arten zu runden** (Wert, Summe, Lösung), um die **Voraussetzungen**, unter denen sie nachweislich funktionieren, und um einen **Test mit Zeugen**, aus dem sich ein Bedarf mit Lücke bauen lässt.

## Warum dieses Problem

Zyklische Schichtmuster sind nicht immer total unimodular: „5 von 7 in Folge“ ist es nicht, „2 von 4“ ist es. Aus „nicht total unimodular“ folgt nur, dass es **irgendeinen** Bedarf mit gebrochener Ecke gibt, nicht, dass der eigene Bedarf betroffen ist, und nicht, dass die Lücke groß ist. Die Frage ist: Welches Runden genügt unter welchen Voraussetzungen, und was beweist eine lange Reihe von Zufallsbedarfen ohne Lücke?

## Modell

Matrix `M` mit Zeilen für Perioden und Spalten für Schichten, `M[p][j] = 1`, wenn Schicht `j` die Periode `p` deckt (Perioden und Schichten ab 0). Gesucht: min `c·x` mit `M x ≥ b` (oder `= b` bei genauer Besetzung), `x ≥ 0` ganzzahlig. Die LP-Relaxierung löst HiGHS mit dem dualen Simplex, das ganzzahlige Optimum HiGHS-MILP (Lücke 0, Zeitgrenze 5 s, sonst „nicht bestimmt“). Weil ein MILP-Löser auch mit Erfolgsmeldung falsch liegen kann, vergleicht die App im Rundungsvergleich und in der Zufallsserie die Antwort mit dem LP-Wert und den eigenen ganzzahligen Rundungen (bei Widerspruch „nicht bestimmt“); das ist kein unabhängiger Optimalitätsbeweis, und die Bedarfe aus einem Zeugen (Experiment 4) rechnet nur HiGHS. Die eingefrorenen Tabellen rechnet `tools/tum_make_tables.py --check --zweitloeser` mit CP-SAT (OR-Tools) nach (in einem vollständigen Lauf wich kein Feld ab); Tests tun das für Zufallsinstanzen und die Tabellen zur exakten Besetzung. Alle Bedarfe sind erfunden; Zufall kommt nur aus SplitMix64 (`tum_rng.py`), Bedarf je Periode 0 bis 10. Formeln und Beweise stehen im Expander **📐 Mathematische Formulierung** der App.

**Spaltenform:** Es gibt eine zyklische Reihenfolge der Perioden, in der jede Schicht ein zusammenhängender Block ist. **Zeilenform:** Es gibt eine zyklische Reihenfolge der Schichten, in der für jede Periode die deckenden Schichten zusammenhängen. Beide entscheidet die App durch eine Tiefensuche über die Reihenfolge mit gemerkten Sackgassen und einer Knotengrenze (dann „offen“).

## Methodik

| Weg | Regel |
|---|---|
| Wert runden | LP-Wert auf ein Vielfaches des gemeinsamen Kostensatzes aufrunden (bei Kosten 1: aufrunden). Nur eine Zahl, keine Lösung. |
| Summenregel | Summe `T` der LP-Lösung abrunden und aufrunden, je ein LP mit Summe `= T`; billigster zulässiger Zweig, bei Gleichstand der ganzzahlige. |
| Lösung blind aufrunden | jede Schichtzahl einzeln aufrunden (nur bei `≥`) |
| aufrunden und streichen | danach überzählige Schichten streichen: teuerste zuerst, bei Gleichstand die kleinste Nummer |

**Test auf totale Unimodularität** in vier Stufen mit drei Ausgängen (nicht TU mit Zeuge, TU, offen): (1) Intervallmatrix, auch nach Umsortieren, oder Inzidenzmatrix eines bipartiten Graphen; (2) Suche nach einem ungeraden Kreis (k×k, k ungerade, zwei Einsen je Zeile und Spalte; Knotengrenze 300 000); (3) alle quadratischen Teilmatrizen, wenn es höchstens 3 000 000 sind (12×12 hat 2 704 011); (4) Ghouila-Houri bis 13 Zeilen oder Spalten. Stufe 3 und 4 sind vollständig, aber exponentiell.

**Lösung nach dem Beweis:** Bei Spaltenform und gleichen Kosten baut die App in drei sichtbaren Schritten eine ganzzahlige Lösung mit aufgerundet-LP-vielen Schichten.

**Bedarf aus einem Zeugen:** Aus einer Teilmatrix `B` mit `|det B| ≥ 2` einer 0/1-Matrix entstehen Bedarf und Kosten, für die das LP genau ein Optimum hat und dieses gebrochen ist.

## Was bewiesen ist (eigene Herleitungen, nicht extern geprüft)

Alle Beweise stehen im 📐-Expander; die Aussagen sind in `tests/` auf Instanzen nachgerechnet.

1. **Zeilenform und Summenregel:** Bei fester ganzzahliger Summe ist jede Ecke ganzzahlig, die Wertfunktion der Summe ist konvex, also ist der billigere der beiden Summenzweige das ganzzahlige Optimum, für **beliebige** Kosten, auch bei `=` (dann zeigt die Regel auch Unzulässigkeit an). Bei c = 1 und `≥` ist das Optimum der aufgerundete LP-Wert; bei `=` gilt das nur, wenn es überhaupt eine ganzzahlige Lösung gibt. Der Kerngedanke (bei fester Summe ist das Restsystem TU) steht auch bei D. Gijswijt (2005), „Integer decomposition for polyhedra defined by nearly totally unimodular matrices“, *SIAM Journal on Discrete Mathematics* 19(3), 798–806, gelesen in der [Autorenfassung im Repositorium des CWI](https://ir.cwi.nl/pub/13372/13372B.pdf), Prop. 1; dort geht es um die ganzzahlige Hülle.
2. **Ein Block je Schicht, gleiche Kosten, ganzzahliger Bedarf, `≥`** (Obergrenzen je Schicht erlaubt, LP zulässig): Das ganzzahlige Optimum ist die aufgerundete LP-Schichtzahl. **Alle vier Voraussetzungen gehören dazu.**
3. **Bedarf aus einem Zeugen** (nur für 0/1-Matrizen): Der LP-Wert ist ganzzahlig, das einzige Optimum gebrochen, also kostet jede ganzzahlige Lösung mindestens 1 mehr. Der Gedanke ist die Rückrichtung des Satzes von Hoffman und Kruskal.

**Nicht TU heißt nur:** Es gibt irgendeinen Bedarf und irgendwelche Kosten mit Lücke. Ob Ihre Instanz dazugehört, sagt der Test nicht.

## Befunde (gemessen, keine Behauptungen)

### Drei Rundungen auf zwölf Instanzfamilien

Je Familie die Zufalls-Seeds ab 1 (2 000 Instanzen, bei 24 Perioden 400), Bedarf je Periode 0 bis 10, Zähleinheit Instanzen. **„Optimum über Wert-Rundung“ hängt nicht am Löser.** Die Spalten mit * zählen unter den Instanzen mit **gebrochener LP-Ecke** und hängen davon ab, welche optimale Ecke HiGHS liefert; „zu teuer“ in Kosteneinheiten über dem Optimum.

| Familie | Instanzen | Optimum über Wert-Rundung | gebrochene LP-Ecke * | Wert-Rundung trifft * | Summenregel liefert die Lösung * | blind aufgerundet optimal (Median / höchstens zu teuer) * | gestrichen optimal (höchstens zu teuer) * |
|---|---|---|---|---|---|---|---|
| Längen 3 und 5 ohne Umlauf, Kosten 3 und 4, 7 Perioden | 2 000 | 0 | 0 | – | – | – | – |
| ein Block 5 von 7, Kosten 1 | 2 000 | 0 | 478 | 478 | 478 | 0 (2 / 5) | 474 (1) |
| gleich lang 3 von 7, Kosten je Start 1 bis 9 | 2 000 | 4 | 33 | 29 | 33 | 0 (11 / 24) | 26 (2) |
| gleich lang 5 von 7, Kosten je Start 1 bis 9 | 2 000 | 64 | 371 | 307 | 371 | 0 (4 / 18) | 354 (2) |
| Längen 3 und 5, Kosten 1, 7 Perioden | 2 000 | 0 | 481 | 481 | 426 | 0 (2 / 5) | 477 (1) |
| Längen 3 und 5, Kosten 3 und 4, 7 Perioden | 2 000 | 2 | 478 | 476 | 474 | 0 (10 / 21) | 0 (5) |
| 10 Zufallsblöcke, Kosten 1, 8 Perioden | 2 000 | 0 | 295 | 295 | 283 | 0 (1 / 3) | 295 (0) |
| 10 Zufallsblöcke, Kosten 1 bis 9, 8 Perioden | 2 000 | 22 | 122 | 100 | 109 | 0 (5 / 12) | 108 (3) |
| geteilt 2-1-2, Kosten 1, 7 Perioden | 2 000 | 0 | 938 | 938 | 938 | 0 (1 / 5) | 851 (1) |
| geteilt 2-1-2, Kosten 1, 12 Perioden | 2 000 | 0 | 1 014 | 1 014 | 788 | 0 (2 / 4) | 884 (1) |
| geteilt 2-1-2, Kosten 1, 24 Perioden | 400 | 6 | 278 | 272 | 131 | 0 (3 / 9) | 216 (1) |
| K4-Muster, 6 Perioden, 4 Schichten, Kosten 1 | 2 000 | 3 | 522 | 519 | 287 | 0 (2 / 2) | 514 (1) |

* **Blindes Aufrunden der Lösung** traf in keiner Zeile dieser Tabelle das Optimum, wenn die LP-Ecke gebrochen war. **Nach dem Streichen** ist die Lösung in 10 der 11 Familien mit gebrochener Ecke in mindestens 77 % dieser Fälle optimal; bei den Längen 3 und 5 mit Kosten 3 und 4 aber in keinem (Median 2 zu teuer). Beide Zahlen gehören zusammen; nur die erste zu nennen, wäre ein Strohmann.
* **Zeilenform:** In den vier Familien mit Zeilenform (die drei gleich langen Blockfamilien und geteilt auf 7 Perioden) lieferte die Summenregel die Lösung in allen Fällen mit gebrochener Ecke. Über weitere 11 Größen mit Kosten 1 bis 9 (11 000 Instanzen, Zufalls-Seeds 10 001 bis 11 000 je Größe): 708 gebrochene Ecken, 708-mal die optimale Lösung.
* Liefert die Summenregel nur die Schranke, ist diese trotzdem gültig. In den Familien mit Kosten 1 und Längen 3 und 5 bzw. 10 Zufallsblöcken war sie in allen 55 bzw. 12 solchen Fällen das Optimum. Bei den Zufallsblöcken mit Kosten 1 bis 9 lieferte 3-mal der andere Zweig eine ganzzahlige Lösung, 2-mal davon optimal, höchstens 3 zu teuer (diese Zahlen hängen an der gelieferten Ecke).
* **Ungleiche Kosten brechen die Wert-Rundung, nicht die Summenregel in Zeilenform:** Bei gleich langen Blöcken 5 von 7 mit Kosten 1 bis 9 lag das Optimum in 64 von 2 000 Instanzen über dem aufgerundeten LP-Wert; die Summenregel lieferte in allen 371 Fällen mit gebrochener Ecke die Lösung.

### Der Satz, seine Gegenproben

Ein Block je Schicht, Kosten 1, `≥`, Zufallsblöcke:

| Stichprobe | zulässige Instanzen | Verletzungen | Verfahren aus dem Beweis falsch |
|---|---|---|---|
| ohne Obergrenzen (3 bis 12 Perioden, 2 bis 14 Schichten, Bedarf 0 bis 7), davon 7 157 mit ineinander liegenden Blöcken und 809 mit gebrochener Ecke | 8 000 | 0 | 0 |
| mit Obergrenzen je Schicht, zwei Größenklassen (3 bis 9 bzw. 5 bis 12 Perioden), davon 14 766 mit ineinander liegenden Blöcken | 15 265 | 0 | 0 |

Die **Abkürzung** – nur die Summe der ersten LP-Ecke aufrunden und neu lösen – lieferte ohne Obergrenzen in 33 von 809 Fällen mit gebrochener Ecke wieder eine gebrochene Ecke (löserabhängig): Dort stimmt der Wert, die Lösung fehlt. Der Satz hat daher ein eigenes Verfahren.

Gegenproben mit je einer gelockerten Voraussetzung (4 bis 8 Perioden, 3 bis 8 Schichten, Bedarf 0 bis 3):

| gelockert | Satz verletzt |
|---|---|
| Kosten 1 bis 3 je Schicht gezogen statt gleich (sind zufällig alle gleich, wird auf ihr Vielfaches aufgerundet) | 22 von 10 000 |
| genaue Besetzung statt `≥` | 9 von 991 LP-zulässigen |
| eine Schicht in mindestens zwei Blöcke geteilt | 0 von 35 609 |

Die letzte Zeile ist **kein** Zeichen, dass eine geteilte Schicht unschädlich wäre: Schon 6 Perioden und 4 Schichten, davon **eine** geteilte, reichen. Beim K4-Muster mit den Schichten {0,1,2}, {2,3,4}, {4,5,0} und {1,3,5} und Bedarf 1 ist der LP-Wert 2, das Optimum 3. Von allen 4 096 Bedarfen 0 bis 3 liegt bei 20 das Optimum über dem aufgerundeten LP-Wert, von den 64 Bedarfen aus 0 und 1 nur bei „überall 1“. Auf bis zu 5 Perioden liegt bei Bedarf 1 und Kosten 1 für keine Schichtfamilie das Optimum über dem aufgerundeten LP-Wert (alle Familien ohne ineinander liegende Schichten, die jede Periode decken: 2, 9, 114 und 6 894 für 2 bis 5 Perioden).

### Die Falle: eine Nullserie aus Zufallsbedarfen

Geteilte Schichten „2 an, 1 Pause, 2 an“ an jeder Periode, Kosten 1. Gezählt: Bedarfsvektoren mit ganzzahligem Optimum über dem aufgerundeten LP-Wert. Zufallsserien mit den Zufalls-Seeds ab 1; die Kästen sind vollständig (ganzzahliges Optimum durch dynamische Programmierung, LP je Drehklasse).

| Perioden | Zufall 0 bis 1 / 0 bis 3 / 0 bis 10 | Kasten 0/1 vollständig | Kasten 0 bis 2 vollständig |
|---|---|---|---|
| 7 | 0 / 0 / 0 von je 2 000 | 0 von 128 | 0 von 2 187 |
| 8 | 7 / 3 / 6 von je 2 000 | 1 von 256 | 13 von 6 561 |
| 9 | – | 9 von 512 | 147 von 19 683 |
| 10 | – | 11 von 1 024 | – |
| 11 | – | 1 von 2 048 | – |
| 12 | **0 / 0 / 0 von je 2 000** | **1 von 4 096** | 28 von 531 441 |
| 14 | – | 700 von 16 384 | – |
| 16 | – | 1 553 von 65 536 | – |
| 18 | 71 / 17 / 3 von je 2 000 | – | – |
| 24 | 55 / 24 / 14 von je 600 | – | – |

* **Bei 7 Perioden ist die Null ein Satz:** Mit der Umnummerierung Periode p → 2p mod 7 wird „2 an, 1 Pause, 2 an“ zu allen sieben Viererblöcken; ebenso wird „1 an, 1 aus, 1 an, 1 aus, 1 an“ durch den Faktor 3 zu allen Dreierblöcken.
* **Bei 12 Perioden ist die Null der Zufallsserien ein blinder Fleck:** Der 0/1-Kasten enthält genau einen Fehlfall, „überall 1“ (LP 3, ganzzahlig 4).
* Die Häufigkeit hängt an Periodenzahl und Bedarfsspanne und wächst **nicht** gleichmäßig mit der Periodenzahl (11 Perioden: 1 Fehlfall im 0/1-Kasten, 10 Perioden: 11).

### Genaue Besetzung

7 Perioden, alle 78 125 Bedarfe aus 0 bis 4, `M x = b`:

| Muster | LP zulässig | LP zulässig, ganzzahlig unzulässig |
|---|---|---|
| ein Block, 5 in Folge | 544 | 172 |
| ein Block, 3 in Folge | 2 336 | 598 |
| Längen 3 und 5 | 6 088 | 1 |

Bei einer Länge ist die LP-Lösung eindeutig (die Matrix ist regulär): gebrochen heißt dort ganzzahlig unzulässig. Bei zwei Längen ist der eine Fehlfall „überall 1“: Das LP ist zulässig, aber 7 ist keine Summe aus Dreien und Fünfen.

### Test auf totale Unimodularität

* 6 000 Zufalls-0/1-Matrizen bis 6×6: Determinanten-Suche und Ghouila-Houri (über Zeilen und über Spalten) waren in allen Fällen einig; 916 nicht TU, kleinste Zeugengröße 3 / 4 / 5 in 890 / 25 / 1 Fällen. Der aus dem Zeugen gebaute Bedarf hatte in 916 von 916 Fällen das vorhergesagte, gebrochene LP-Optimum und ein teureres ganzzahliges Optimum.
* Die Kreissuche allein (vollständig durchsucht) fand auf den ersten 4 000 dieser Matrizen bei 597 von 614 nicht TU einen Zeugen, bei keiner TU-Matrix einen. **Kein Fund ist kein Beweis.**
* 600 Netzwerkmatrizen aus Zufallsbaum und Bögen (4 bis 7 Knoten, 3 bis 7 Bögen), 595 davon mit Einträgen −1: bei keiner ein Zeuge (Satz: immer TU).
* Beispiel 5 von 7: kleinster Zeuge der Determinanten-Suche in den Zeilen 0, 1, 3 und Spalten 1, 3, 4; gebaut wird Bedarf (1,1,0,1,0,0,0) mit Kosten (4,2,2,2,2,3,4): LP 3, ganzzahlig 4. Mit **gleichen** Kosten kann es bei einem Block je Schicht eine solche Lücke über das Aufrunden hinaus nicht geben; sie kommt aus den gebauten Kosten. Die App nimmt den Zeugen aus Stufe 2 (Kreissuche) und kann deshalb andere Zahlen zeigen.

### Nebenbefund zur Schichtplanungs-Demo

Das Preset mit Ganzzahligkeitslücke der [Schichtplanungs-Demo](https://github.com/sebastian-hanisch/shift-demo) (Stand ihres Codes beim Bau dieser Demo: eine Länge von 5 Stunden, mit Umlauf) ist eine reine Rundung: Mit Kosten 1 je Schicht ist der LP-Wert 79/3, das ganzzahlige Optimum 27, also der aufgerundete LP-Wert (Satz 2). Der Bedarfsvektor steht in `tests/test_claims.py`.

## Befunde und Korrekturen gegenüber früheren Rechnungen

* Nullen beim geteilten Muster mit **7 Perioden** sind kein Hinweis auf Seltenheit, sondern folgen aus dem Satz nach Umnummerieren.
* „Aufrunden der Lösung trifft das Optimum nie“ gilt in diesen Familien nur für das **blinde** Aufrunden; mit Streichen sieht das Bild anders aus (Tabelle oben).
* Ein kurzer Schluss „Blöcke je Schicht, also liefert die Summenregel die Lösung“ ist **falsch**: Bei ineinander liegenden Blöcken mit ungleichen Kosten ist der Zweig mit Summe 2 unzulässig, der Zweig mit Summe 3 hat nur eine gebrochene Ecke zu 25/2, und das Optimum kostet 13 (Beispiel in Experiment 2).
* Bei einem Block je Schicht ist mit gleichen Kosten der **Wert** garantiert, die ganzzahlige **Lösung** liefert die Summenregel allein nur in Zeilenform garantiert.
* Die Zeilenform wird hier **entschieden** (ja, nein oder offen an der Knotengrenze) statt nur an einigen festen Reihenfolgen probiert.
* Der 0..2-Kasten bei 12 Perioden ist hier vollständig gerechnet (28 von 531 441).

## Ehrliche Grenzen

* Der Bedarf ist erfunden und je Periode unabhängig gezogen. Die Sätze gelten für die Struktur der Matrix, nicht für „Schichtplanung“ allgemein: Ruhezeiten, Qualifikationen, Fixkosten und mehrtägige Regeln fehlen, und zusätzliche Nebenbedingungen können totale Unimodularität zerstören.
* Alle Zahlen zu gebrochenen Ecken, zur Lösungs-Rundung und zur Summenregel außerhalb der Zeilenform hängen daran, welche optimale Ecke HiGHS (dualer Simplex) liefert. Ob das Polytop bei fester Summe überhaupt eine gebrochene Ecke **hat**, ist für diese Fälle nicht gezählt.
* Die vollständige TU-Prüfung ist exponentiell. Für große Matrizen ohne erkannte Struktur und ohne ungeraden Kreis bleibt das Ergebnis **offen**; eine Erkennung in polynomieller Zeit über Seymours Zerlegungssatz (so C. Chekuri, [Vorlesungsskript CS 586](https://courses.grainger.illinois.edu/cs586/sp2022/main.pdf)) ist nicht gebaut.
* Die Reihenfolgesuche ist im schlechtesten Fall exponentiell und hat eine Knotengrenze.
* Die eigenen Herleitungen sind nicht extern geprüft. Ein Literaturwert als Referenztest ist offen; die Gegenbeispiele sind eigene.
* Die Zufallsserie in Experiment 5 dauerte auf dem Messrechner etwa 10 bis 20 Sekunden (auf langsameren Rechnern länger) und bricht nach 40 Sekunden mit der Zahl der geprüften Bedarfe ab.

## Verifikation

* **Kern-Einheiten** an Mini-Instanzen mit Handwerten (`tests/test_algorithm.py`, `tests/test_struktur.py`, `tests/test_tu.py`), Randfälle (`tests/test_edge_cases.py`).
* **Orakel** (`tests/test_oracle_totale_unimodularitaet.py`): alle Ecken in exakter Bruchrechnung, ganzzahlige Aufzählung, Bruch-Determinanten, alle Vorzeichenwahlen, alle Spaltenreihenfolgen, networkx (Bipartitheit, Baumwege).
* **Eigenschaften** (`tests/test_eigenschaften_totale_unimodularitaet.py`): Drehen, Umsortieren, Transponieren, Zusatzschicht, Schrankenkette.
* **Zahlen dieser README** (`tests/test_claims.py`): gegen die eingefrorene Datei `tum_tabellen.json` und, soweit löserunabhängig, neu gerechnet (0/1-Kästen bis 12 und 0..2-Kästen bis 9 Perioden sowie die Antiketten bis 4 Perioden vollständig, die Zeugen-, Kreis- und Netzwerkzählung, genaue Besetzung bei einer Länge mit ganzzahliger Matrixinversion, die Presets, „Optimum über Wert-Rundung“ für die drei Familien mit ungleichen Kosten ganz und für alle Familien an den ersten 200 Zufalls-Seeds). Nicht in jedem Testlauf neu gerechnet werden die größeren Stichproben und die löserabhängigen Zahlen; sie stehen eingefroren in `tum_tabellen.json` (`python tools/tum_make_tables.py --check`, etwa 10 Minuten).
* **Oberfläche:** AppTest für jedes Preset samt Knöpfen, alle Regler an den Grenzen, alle Muster, Experiment-Schalter, TU-Matrizen, Reiter, Permalink, ausgeblendete Regler, Layout, Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-Oberfläche |
| `tum_instances.py` | Muster, Kosten, Bedarf, Netzwerkmatrizen |
| `tum_core.py` | LP, ganzzahlige Referenz, die Rundungen, Nachweis der Brüche |
| `tum_struktur.py` | Zeilen- und Spaltenform, Verfahren aus dem Beweis |
| `tum_tu.py` | TU-Test in vier Stufen, Bedarf aus einem Zeugen |
| `tum_evaluation.py` | Analyse, Ampeln, Verdikte, Zufallsserie |
| `tum_examples.py` | feste Gegenbeispiele und Matrizen |
| `tum_koenig.py` | König-Reiter |
| `tum_tables.py`, `tum_tabellen.json` | vorgerechnete Messreihen |
| `tools/tum_make_tables.py` | rechnet die Messreihen (`--check` vergleicht nur) |
| `tum_visualization.py`, `tum_layout.py`, `tum_pdf_export.py` | Diagramme, fester Kopf, PDF |
| `tum_presets.py`, `tum_constants.py` | Presets, Permalink, Regler |
| `tum_rng.py` | SplitMix64 (Kopie der Vorlage, mit Kopier-Test) |
| `modul_frisch.py` | lädt geänderte Hilfsmodule neu (Kopie, mit Kopier-Test) |
| `tests/` | siehe Verifikation |

## Bewusst nicht umgesetzt

Polynomielle TU-Erkennung über Seymours Zerlegungssatz, PQ-Bäume (die Reihenfolge sucht eine Tiefensuche), Netzwerksimplex, Gomory-Schnitte aus dem Tableau, Fixkosten und Wochenregeln (siehe Schichtplanungs-Demo), eine Hüllenrechnung für einzelne Instanzen. Die Einordnung der Zeile „Summe mindestens aufgerundeter LP-Wert“ als Chvátal-Gomory-Ungleichung bleibt außen vor.

## Lokal ausführen

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Gemessen mit Python 3.14, die CI läuft mit Python 3.12.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy, SciPy, pandas und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Fehlende Ungleichungen: von Ecken bis Runden](https://sebastianhanisch.net/konzepte-polyeder.html).
