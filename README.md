# Matching-Polytop: eine Familie von Ungleichungen genügt – Streamlit-Demo

<!-- TODO nach dem Deploy: direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-matching-polytop-demo.streamlit.app/)** -->

Teil der „Konzepte“-Reihe „Fehlende Ungleichungen: Polyedrische Kombinatorik erklärt“ für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Die Demo [Totale Unimodularität](https://github.com/sebastian-hanisch/totale-unimodularitaet-demo) behandelt den bipartiten Fall: dort ist die Inzidenzmatrix total
unimodular, und die Gradschranken genügen. Hier fällt genau diese Annahme weg: der Graph ist beliebig. Weiter geht es mit dem
[Rundreise-Polytop](https://github.com/sebastian-hanisch/rundreise-polytop-demo) (jeder Knoten genau zwei Partner, alles hängt zusammen).

Gerechnet wird auf kleinen Graphen und auf selbst gewählten Zufallsfamilien: **Zufallsgraphen** G(n, p) und **Karten** (zufällige Punkte, Kante bei Abstand bis zur
Reichweite; ausgedacht, keine echten Daten).

## Warum dieses Problem

Das LP mit nur den Gradschranken kann beim Matching auf Graphen mit ungeraden Kreisen gebrochene Lösungen und einen zu hohen Wert liefern (in den Reihen
unten zwischen 4 und 300 von 300 Graphen mit Wertlücke). Edmonds hat gezeigt, dass **eine** Familie
weiterer Ungleichungen für jeden Graphen genügt, die der ungeraden Knotenmengen. Die Kernfrage der Demo: **Welche davon braucht man, wie findet man sie, ohne alle
aufzuzählen, und wovon hängt ab, wie viele man nachladen muss?**

## Modell

* **Graph** mit Knoten und Kanten, ganzzahlige Gewichte ≥ 1. **Matching:** Kantenmenge, in der kein Knoten zweimal vorkommt; gesucht ist das größte Gewicht,
  nicht notwendig perfekt.
* **LP mit Gradschranken:** max w·x, x ≥ 0, x(δ(v)) ≤ 1 je Knoten (LP-Relaxierung).
* **Ungleichung einer ungeraden Menge** U (|U| ≥ 3 ungerade): x(E[U]) ≤ (|U| − 1)/2.
* **Ganzzahlige Hülle** (Matching-Polytop): konvexe Hülle aller Matching-Vektoren; ihre Eckpunkte heißen Ecken. **Facette:** Ungleichung, die in keiner
  Beschreibung fehlen darf.
* **Lücke** = (LP-Wert − Optimum)/Optimum.
* **Nachladen:** LP lösen (HiGHS, dualer Simplex `highs-ds`), verletzte Ungleichung suchen, zufügen, wiederholen. Verletzt heißt Verletzung über 10⁻⁶,
  „der Wert stimmt“ heißt LP-Wert höchstens Optimum + 10⁻⁵.
* **Zwei Zählstände:** „bis der Wert stimmt“ braucht das Optimum aus einer anderen Quelle; „bis die Regel nichts mehr findet“ weiß das Verfahren selbst (bei Padberg–Rao ist dann nichts mehr verletzt, bei der Komponentenregel nicht immer).

Die Formeln stehen im Expander „📐 Mathematische Formulierung“ der App.

**Instanzfamilien** (Zufall nur über SplitMix64, `mpt_rng.py`):
* **G(n, p):** Paare u < v in fester Reihenfolge, Kante, wenn die nächste Zufallszahl unter p liegt; bei weniger als zwei Kanten wird mit demselben Strom neu
  gezogen. Gewichte danach in Kantenreihenfolge: „alle 1“, „90 bis 110“ oder „1 bis 100“.
* **Karte:** n Punkte mit ganzzahligen Koordinaten 0 bis 100, Kante bei Abstand höchstens r; Gewicht „alle 1“ oder „Nähe“ = 1 + r − aufgerundeter Abstand.

Die Messreihen nutzen je Reihe einen eigenen Seed-Bereich (Instanz i bekommt Basis + i, `mpt_messreihen.py`).

## Methodik

| Verfahren | Was | Art |
|---|---|---|
| Aufzählen (bis 15 Knoten) | alle ungeraden Mengen prüfen, je Runde die am stärksten verletzte; bei Gleichstand die kleinste, die größte oder eine zufällige | exakt, nur klein |
| Padberg–Rao | kleinster ungerader Schnitt unter 1 im Hilfsgraphen mit Zusatzknoten z, gesucht unter den Schnitten eines Gomory-Hu-Baums (Bauart nach Gusfield, Flüsse mit `scipy.sparse.csgraph.maximum_flow`) | exakt, polynomiell |
| Komponentenregel | nur die ungeraden Zusammenhangskomponenten der gebrochenen Kanten | Heuristik |
| eine je Runde / alle je Runde | nur die am stärksten verletzte der gefundenen Ungleichungen oder alle gefundenen (bei Padberg–Rao: alle verletzten Baumschnitte); Gleichstand nach Rundung auf 7 Stellen: Größe der Menge U, dann Knotennummern (Komponentenregel: erste in Knotenfolge) | Auswahlregel |

**Gemeinsames Trennverfahren (`mpt_trennung.py`):** Eingabe ist ein Graph mit Kapazitäten und markierten Knoten und eine Schwelle (hier 1; für Subtour-Ungleichungen
einer Rundreise 2). Kanten mit Kapazität ab der Schwelle werden zusammengezogen, dann entsteht der Gomory-Hu-Baum über alle verbleibenden Knoten. Dass die
Baumschnitte über **alle** Knoten (nicht nur über die markierten) den kleinsten ungeraden Schnitt enthalten, ist eine **eigene Herleitung** (im Modulkopf und im
Mathe-Expander), nicht extern geprüft; die Tests prüfen sie gegen das Aufzählen aller Schnitte.

**Facettenregel** (nach Pulleyblank und Edmonds): x(E[U]) ≤ (|U| − 1)/2 ist eine eigene Facette genau dann, wenn der von U induzierte Graph faktorkritisch und
2-knotenzusammenhängend ist; die Gradschranke bei Grad ≥ 3, bei Grad 2 ohne Dreieck oder am Ende einer Einzelkante.

**Optimum:** Endet Padberg–Rao ganzzahlig, ist die Lösung ein Matching, dessen Gewicht die Schranke der Relaxierung erreicht, also optimal. Bis 15 Knoten prüft
die App zusätzlich ein ganzzahliges Programm (HiGHS-MILP, nur Gradschranken) dagegen. Die Messreihen nehmen das MILP als Referenz.

**Grenzen der App:** Aufzählregeln und Facettenprüfung bis 15 Knoten; Hilfsgraph und Baum bis 12 Knoten gezeichnet; Padberg–Rao und Komponentenregel bis 101
Knoten. Regeln außer Padberg–Rao, alle je Runde, brechen über 15 Knoten nach 150 Runden oder 1 s ab und melden dann „nicht bestimmt“; bei mehr als 600 Kanten
läuft die Komponentenregel in Experiment 5 erst auf Klick.

## Befunde (gemessen, keine Behauptungen)

Alle Reihen sind mit `tools/mpt_make_tables.py` gerechnet und in `mpt_tabellen.json` eingefroren (`--check` rechnet neu und vergleicht). Zahlen nachgeladener
Ungleichungen hängen an der Ecke, die HiGHS bei mehreren Optima liefert; auf einem anderen System können sie abweichen. `tests/test_claims.py` prüft jede
Tabellenzeile gegen die Datei und rechnet Stichproben der Wertlücken, Facettenanteile und ganzzahligen Duale sowie die Handwerte nach (`--check` rechnet alles
neu). `tests/test_zweitpruefung.py` zählt die Graphen mit Wertlücke aller Häufigkeitsreihen mit networkx (Blossom-Verfahren) statt mit dem MILP nach und prüft die
ganzzahligen Duale der Schnittform auf K4 und K6 mit einem zweiten Weg (gelieferte Lösung in ganzen Zahlen nachgerechnet; „keines“ mit SCIP).

### Handbeispiele

* **Hantel** (zwei Dreiecke mit Gewicht 2 je Kante, Verbinder mit Gewicht 1): 20 Matchings, bestes Gewicht 5; das LP mit Gradschranken setzt die Dreieckskanten auf
  ½ und hat den Wert 6 (Lücke 20 %). Von 26 ungeraden Mengen sind 2 Facetten (die Dreiecke), von 6 Gradschranken 2 (an den Enden des Verbinders).
* **Fünf Knoten, alle verbunden, Gewicht 1:** x = ¼ gibt 5/2 und erfüllt alle zehn Dreiecksungleichungen; erst die Menge aller fünf Knoten senkt den Wert auf 2.
  11 ungerade Mengen sind Facetten.

### Wie oft reicht das LP mit Gradschranken nicht? (je 300 Graphen)

| Reihe | mit Wertlücke | Lücke Median | größte | Menge aller Knoten schließt die Lücke |
|---|---|---|---|---|
| G(15; 0,4), alle 1 | 293 | 7,14 % | 7,14 % | 293 von 293 |
| G(15; 0,4), 90 bis 110 | 293 | 6,14 % | 7,05 % | 267 von 293 |
| G(15; 0,4), 1 bis 100 | 181 | 1,98 % | 6,9 % | 135 von 181 |
| G(14; 0,4), alle 1 | 4 | 8,33 % | 8,33 % | n gerade |
| G(14; 0,4), 90 bis 110 | 33 | 0,41 % | 7,89 % | n gerade |
| G(14; 0,4), 1 bis 100 | 86 | 1,21 % | 9,09 % | n gerade |
| G(15; 0,15), 90 bis 110 | 64 | 6,02 % | 13,55 % | 19 von 64 |
| G(15; 0,25), 90 bis 110 | 195 | 5,55 % | 8,3 % | 161 von 195 |
| G(15; 0,7), 90 bis 110 | 300 | 6,57 % | 7,07 % | 260 von 300 |
| G(15; 1,0), 90 bis 110 | 300 | 6,73 % | 7,12 % | 262 von 300 |
| Karte 15, Reichweite 40, alle 1 | 247 | 7,14 % | 16,67 % | 240 von 247 |
| Karte 15, Reichweite 40, Nähe | 219 | 3,57 % | 16,04 % | 49 von 219 |
| Karte 21, Reichweite 30, Nähe | 232 | 3,17 % | 15,34 % | 9 von 232 |

Median und größte Lücke beziehen sich auf die Graphen mit Wertlücke. Die **Parität** (die Menge aller Knoten) ist in den dichten Zufallsgraphen mit ungeradem n
und gleichen oder fast gleichen Gewichten meist die ganze Wertlücke, auf der Karte mit Nähe-Gewichten meist nicht, und bei G(15; 0,15) auch nicht.
In diesen 3.900 Graphen waren alle gelieferten Ecken des LP mit Gradschranken halbzahlig (nur 0, ½, 1). Padberg–Rao endete auf allen 3.900 ganzzahlig und
optimal; die Komponentenregel (alle je Runde) erreichte den richtigen Wert auf allen 2.447 Graphen mit Wertlücke.

### Facetten

Exakt (ganzzahliger Rangtest) an allen 1.245 Graphen mit 2 bis 7 Knoten und mindestens einer Kante: 84.408 Einzelprüfungen, die erkannten Facetten sind in allen
Graphen genau die der Regel (Mengen außerhalb der Regel sind keine Facette oder dieselbe Ungleichung wie eine Gradschranke); dazu 12.450 Zufallsziele, auf denen
das Regelsystem den Wert des besten Matchings erreicht. Von 63.887 ungeraden Mengen erfüllen 10.882 die Bedingung. Für größere Graphen gilt der Satz, nicht diese
Prüfung (im Test bis 5 Knoten mit eigener Bruchrechnung).

| 15 Knoten, je 60 Graphen | Facettenmengen im Mittel (von 16.369) | Menge aller 15 Knoten ist Facette |
|---|---|---|
| G(15; 0,25) | 2,9 % | 18 von 60 |
| G(15; 0,4) | 26,0 % | 52 von 60 |
| G(15; 0,7) | 87,8 % | 60 von 60 |
| Karte 15, Reichweite 40 | 3,0 % | 15 von 60 |

### Wie viele Ungleichungen? Das hängt an der Auswahlregel

Je 100 Graphen mit 15 Knoten, nur die mit Wertlücke; Median (größte) der Ungleichungen **bis der Wert stimmt**:

| Reihe (mit Lücke) | Aufzählen: kleinste | Aufzählen: Zufall | Aufzählen: größte | Padberg–Rao eine / alle (Median) | Komponentenregel alle |
|---|---|---|---|---|---|
| G(15; 0,4), alle 1 (99) | 67 (198) | 9 (33) | 1 (1) | 2 / 2 | 68 (198) |
| G(15; 0,4), 90 bis 110 (99) | 10 (18) | 5 (11) | 1 (5) | 3 / 2 | 10 (18) |
| G(15; 0,4), 1 bis 100 (64) | 2 (9) | 2 (8) | 1 (10) | 1,5 / 2 | 2 (9) |
| Karte 15, alle 1 (84) | 16,5 (89) | 8 (31) | 1 (1) | 3 / 2 | 16,5 (71) |
| Karte 15, Nähe (75) | 2 (7) | 3 (12) | 4 (13) | 2 / 2 | 2 (7) |

* **Dieselben 99 Graphen, im Median 67, 9 oder 1.** Ohne Auswahlregel ist die Zahl keine Aussage.
* **Negativbefund:** Auf der Karte mit Nähe-Gewichten macht die Regel wenig Unterschied (Median 2, 3, 4), und die Reihenfolge dreht sich: „größte“ lädt dort am
  meisten nach. Der große Abstand hängt an der Familie.
* Zählstand „bis die Regel nichts mehr findet“: auf den drei G-Reihen und der Karte mit Nähe dieselben Mediane; auf der Karte mit Gewicht 1 bei „Zufall“ 8,5 statt 8.
  Die Höchstwerte sind teils größer (etwa „größte Menge“ in G(15; 0,4), alle 1: 2 statt 1).
* **Nur Facettenmengen zuzulassen** ändert bei „kleinste“ die Mediane in keiner der fünf Reihen. In G(15; 0,4), alle 1, ist keine der 7.469 mit „kleinste“
  gewählten Mengen eine Nicht-Facette: die vielen Schritte kommen dort nicht von Mengen, die keine Facetten sind. „Zufall“ wählt dort 170 von 1.067 Mengen, die keine
  Facettenmengen sind.
* Die exakten Regeln (Aufzählen und Padberg–Rao) endeten auf allen 421 Graphen mit Wertlücke ganzzahlig; die Komponentenregel (alle bzw. eine je Runde) auf 420
  (einmal richtiger Wert, aber gebrochene Lösung).

### Trennen ohne Aufzählen

Zufallsgraphen mit mittlerem Grad 4 (p = 4/(n − 1)), je 100 Graphen, nur mit Wertlücke; Ungleichungen **bis das Verfahren nichts mehr findet** (bei Padberg–Rao ist dann nichts mehr verletzt), beide alle je Runde:

| Reihe | mit Wertlücke | Padberg–Rao Median / größte | Komponentenregel Median / größte | Komponentenregel erreicht den Wert |
|---|---|---|---|---|
| G(40; 4/39), 90 bis 110 | 49 | 2 / 38 | 12 / 70 | 49 von 49 |
| G(41; 4/40), 90 bis 110 | 68 | 2 / 13 | 20 / 66 | 68 von 68 |
| G(80; 4/79), 90 bis 110 | 60 | 2 / 91 | 37,5 / 141 | 57 von 60 |
| G(81; 4/80), 90 bis 110 | 65 | 2 / 129 | 50 / 111 | 65 von 65 |
| G(40; 4/39), 1 bis 100 | 28 | 2 / 8 | 1 / 5 | 26 von 28 |
| G(41; 4/40), 1 bis 100 | 30 | 2 / 8 | 1 / 4 | 29 von 30 |
| G(80; 4/79), 1 bis 100 | 29 | 2 / 15 | 1 / 5 | 29 von 29 |
| G(81; 4/80), 1 bis 100 | 25 | 2 / 4 | 1 / 3 | 25 von 25 |

Padberg–Rao endete auf allen 354 Graphen mit Wertlücke ganzzahlig und optimal. Dass das so sein muss: Ist nichts mehr verletzt, liegt die Ecke des LP im
Matching-Polytop (Edmonds) und ist dann auch dessen Ecke. Die Komponentenregel verfehlte den Wert auf 6 dieser 354. „Wenige Ungleichungen“ gilt nur im Median:
die größte Zahl bei Padberg–Rao ist 129.

Ein Zufallsgraph, auf dem die Komponentenregel in der App sichtbar stehen bleibt, lädt der Knopf in Experiment 5 (n = 15, p = 25 %, Gewichte 1 bis 100,
Zufalls-Seed 139).

### Duale Seite: TDI

Ein System ist **total dual ganzzahlig (TDI)**, wenn für jedes ganzzahlige Zielgewicht mit endlichem Maximum das Dual eine ganzzahlige beste Lösung hat. Je
Versuch: ganzzahliges Dual (MILP über alle Dualvariablen) gegen das beste Matching aus der Aufzählung.

* Gradschranken mit allen x(E[U]), nur die Facettenzeilen und (für perfekte Matchings auf K4 und K6) x(E[U]) mit Gradgleichungen: in allen 42 Reihen mit zusammen
  6.410 Versuchen (K4 bis K7, G(7; 0,5), G(8; 0,5); Gewichte 1, 0 bis 3, 0 bis 20) gab es ein ganzzahliges Dual mit dem richtigen Wert. Das ist eine Stichprobe; der
  Satz dazu stammt von Cunningham und Marsh.
* Perfektes Matching in **Schnittform** (x(δ(U)) ≥ 1):

| Graph | Gewicht 1 | Gewichte 0 bis 3 | Gewichte 0 bis 20 |
|---|---|---|---|
| K4 | 0 von 1 | 197 von 200 | 200 von 200 |
| K6 | 0 von 1 | 190 von 200 | 200 von 200 |

(Zahl der Versuche **mit** ganzzahligem Dual vom richtigen Wert.) Mit Zufallsgewichten 0 bis 20 fand keiner der je 200 Versuche einen Fehlfall, obwohl das
System nicht TDI ist.
* Ein gebrochenes LP-Dual des Lösers sagt nichts: etwa in G(8; 0,5), Gewicht 1, mit allen x(E[U]) war es in 72 von 200 Versuchen gebrochen, obwohl es in jedem dieser
  Versuche auch ein ganzzahliges gab.
* Zwei Zeilen {x₁ + x₂ ≤ 0, x₁ − x₂ ≤ 0} sind nicht TDI; mit der überflüssigen Zeile x₁ ≤ 0 gibt es das ganzzahlige Dual (live in der App).

### Blütenpreise als Dualwerte

Der gewichtete Blossom-Algorithmus (Demo [Weighted Blossom](https://github.com/sebastian-hanisch/weighted-blossom-demo), hier als Kopie nur für die Messreihe)
sucht erst die größte Zahl k von Paaren, dann die kleinsten Kosten. Mit u = y/2 und δ = min u sind (u − δ, Blütenpreise z, 2δ für die Gleichung x(E) = k) auf
**600 von 600** Karten (8 bis 14 Punkte, Reichweite 30, 40 oder 50) dual zulässig, mit dem Wert des LP „max Σ (größte Kosten + 1 − Kosten)·x, Grad ≤ 1,
alle ungeraden Mengen, x(E) = k“. Die z sind **ein** optimales Dual, nicht „das“: HiGHS liefert dieselben Mengenpreise nur auf 9 Karten. 458 Karten haben
mindestens eine Menge mit Preis; von zusammen 975 solchen Mengen sind 39 keine Facettenmengen.

## Ehrliche Grenzen

* Alle Häufigkeiten gelten für die genannten, selbst gewählten Zufallsfamilien. Das ist keine Aussage über Graphen im Allgemeinen und kein Anwendungsnachweis.
* Zahlen nachgeladener Ungleichungen, Runden und gebrochene Ecken hängen an Auswahlregel, Löser und System.
* Die Auswahlregeln sind nur bei 15 Knoten verglichen, die Facettenanteile nur bis 15 Knoten; Padberg–Rao ist bis 81 Knoten gemessen (die App erlaubt bis 101).
* Blossom-Verfahren und Nachladen sind nicht nach Laufzeit verglichen.
* Edmonds' Satz wird nicht bewiesen; polynomielles Trennen heißt nicht, dass das LP mit allen Ungleichungen klein ist.
* Die Sätze sind nach Vorlesungsskripten und Lehrbuchauszügen zitiert; die Originalarbeiten sind nicht gelesen.
* Die App rechnet mit Gleitkommazahlen (Toleranz 10⁻⁶); die Maximalflüsse mit auf 10⁻⁷ gerundeten Kapazitäten.

## Befunde und Korrekturen gegenüber früheren Rechnungen

* **Hantel und Padberg–Rao:** Erwartet war, dass der Gomory-Hu-Baum an der halben Lösung beide Dreiecksschnitte liefert. Er liefert nur einen ungeraden Nullschnitt
  (die drei Teile abc, def und z hängen mit Kapazität 0 zusammen, und z ist bei geradem n nicht markiert). Padberg–Rao lädt deshalb auf der Hantel in den
  folgenden Runden noch weitere Mengen nach, darunter solche ohne eigene Facette (in der Messung vier Mengen statt zwei). Die App zeigt das offen an; die
  Komponentenregel lädt dort genau die beiden Dreiecke.
* **Parität** erklärt die Lücke nicht allgemein: nicht auf der Karte mit Nähe-Gewichten (49 von 219 bzw. 9 von 232) und nicht in G(15; 0,15) (19 von 64).
* **Auswahlregel:** Der große Unterschied verschwindet auf der Karte mit Nähe-Gewichten, und dort ist „größte Menge“ die schlechteste der drei Aufzählregeln.
* **Komponentenregel:** Auf den Häufigkeitsreihen (bis 21 Knoten) erreichte sie auf jedem Graphen mit Wertlücke den Wert; auf den großen Reihen verfehlt sie ihn auch bei Gewichten 1 bis 100
  (40 und 41 Knoten).

## Tests

`python -m pytest tests/ -q` (275 Tests, mit `pytest-xdist` und `-n 4` etwa eine Minute):

* **Mini-Instanzen je Einheit** (`test_algorithm.py`, `test_trennung.py`), Randfälle (`test_edge_cases.py`).
* **Orakel** (`test_oracle_matching_polytop.py`): Gomory-Hu gegen networkx; ungerade Schnitte (Schwelle 1 und 2) gegen das Aufzählen aller Schnitte; Padberg–Rao
  gegen das Aufzählen aller ungeraden Mengen; Optimum gegen eine Dynamik über Knotenmengen, gegen networkx (Blossom) und gegen das LP mit allen ungeraden Mengen;
  Facettenregel gegen einen Rangtest mit Brüchen an allen Graphen bis 5 Knoten.
* **Eigenschaften** (`test_eigenschaften_matching_polytop.py`): keine Ungleichung schneidet ein Matching ab, der Wert fällt monoton, exakte Trennung endet
  ganzzahlig und optimal, Skalieren, Umnummerieren, bipartit ohne Facettenmengen.
* **Zweite Prüfwege** (`test_zweitpruefung.py`): Graphen mit Wertlücke mit networkx nachgezählt, ganzzahlige Duale der Schnittform nachgerechnet bzw. mit SCIP.
* **Verdikte** an den Schwellen, **Presets** (jedes zeigt, was sein Hilfetext sagt), **Claims** (`test_claims.py`), **Kopien** (SplitMix64-Vorlage,
  `modul_frisch.py`, Blossom-Kopie; übersprungen, wenn die Quelle fehlt), App-Zustände, Layout, Footer, Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App mit den Experimenten 1 bis 6 |
| `mpt_trennung.py` | gemeinsames Trennverfahren: Zusammenziehen, Maximalfluss, Gomory-Hu-Baum, ungerade Schnitte (ohne Streamlit, nur numpy und scipy) |
| `mpt_nachladen.py` | Hilfsgraph, Padberg–Rao, Komponentenregel, Auswahlregeln, Lauf |
| `mpt_aufzaehlen.py` | alle ungeraden Mengen als Bitmasken |
| `mpt_facetten.py` | faktorkritisch, 2-zusammenhängend, Gradschranken |
| `mpt_lp.py`, `mpt_referenz.py` | LP (HiGHS) und ganzzahlige Referenz mit Zeitgrenze |
| `mpt_dual.py` | TDI-Rechnungen und Prüfung der Blütenpreise |
| `mpt_instanzen.py`, `mpt_rng.py` | Graphen, SplitMix64 |
| `mpt_evaluation.py`, `mpt_messreihen.py` | Auswertung, Verdikte, Messreihen |
| `mpt_visualization.py`, `mpt_pdf_export.py` | Zeichnungen, PDF-Bericht |
| `mpt_presets.py`, `mpt_constants.py`, `mpt_layout.py` | Presets und Permalink, Grenzen und Texte, fester Kopf |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `mpt_tabellen.json` | vorgerechnete Messreihen |
| `tools/mpt_make_tables.py` | Erzeuger der Tabellen (`--check`, `--teil`) |
| `tools/mpt_bluete_quelle.py` | Kopie des gewichteten Blossom-Algorithmus (nur für die Messreihe) |
| `tests/` | siehe oben |

## Bewusst nicht umgesetzt

* Kein eigener Blossom-Lauf in der App (dafür [Blossom](https://github.com/sebastian-hanisch/blossom-demo) und
  [Weighted Blossom](https://github.com/sebastian-hanisch/weighted-blossom-demo); dort heißen die Knoten „Ecken“).
* Keine Chvátal-Gomory-Rechnung (dafür [Chvátal-Gomory](https://github.com/sebastian-hanisch/chvatal-gomory-demo)), keine erweiterten Formulierungen
  (ein Reiter in der [Rundreise-Demo](https://github.com/sebastian-hanisch/rundreise-polytop-demo)), keine stabilen Mengen
  (dafür [Stabile Mengen](https://github.com/sebastian-hanisch/stabile-mengen-polytop-demo)).
* Keine Hüllenrechnung des ganzen Polytops und keine 3D-Ansicht (siehe [Matroid-Polytop](https://github.com/sebastian-hanisch/matroid-polytop-demo)).
* Der Gomory-Hu-Baum selbst ist Thema der [Gomory-Hu-Demo](https://github.com/sebastian-hanisch/gomory-hu-demo).

## Lokal ausführen

Entwickelt mit Python 3.14; die CI prüft mit Python 3.12.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -q
```

Gebaut mit Streamlit, Plotly, NumPy, SciPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Fehlende Ungleichungen: von Ecken bis Runden](https://sebastianhanisch.net/konzepte-polyeder.html).
