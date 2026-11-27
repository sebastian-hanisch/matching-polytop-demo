"""Konstanten: Regler-Grenzen, Rechengrenzen, Farben, Presets, Namen und Beschreibungen der Auswahlregeln."""

import mpt_instanzen as I
import mpt_nachladen as N

FAMILIEN = ("hantel", "k5", "bipartit", "gnp", "karte")
ZUFALLSFAMILIEN = ("gnp", "karte")
FAMILIEN_NAMEN = {
    "hantel": "Hantel (zwei Dreiecke, ein Verbinder)",
    "k5": "Fünf Knoten, alle verbunden",
    "bipartit": "Bipartiter Graph (fest)",
    "gnp": "Zufallsgraph G(n, p)",
    "karte": "Karte (Punkte mit Reichweite)",
}
FAMILIEN_HILFE = {
    "hantel": "Fester Graph mit sechs Knoten: Dreiecke abc und def (Gewicht 2 je Kante), verbunden durch die Kante cd (Gewicht 1).",
    "k5": "Fester Graph: fünf Knoten, alle zehn Paare verbunden, jede Kante mit Gewicht 1.",
    "bipartit": "Fester Graph mit zwei Spalten zu je fünf Knoten, Kanten nur zwischen den Spalten, ungleiche Gewichte.",
    "gnp": "Jedes der n(n−1)/2 Paare ist unabhängig mit Wahrscheinlichkeit p eine Kante (mindestens zwei Kanten, sonst neu gezogen).",
    "karte": "n zufällige Punkte in einem Quadrat mit Seitenlänge 100; eine Kante, wo der Abstand höchstens die Reichweite ist. Ausgedachtes Modell, keine echten Daten.",
}
GEWICHTE_NAMEN = {I.EINS: "alle 1", I.NAHE_BEIEINANDER: "90 bis 110", I.WEIT: "1 bis 100", I.NAEHE: "Nähe (kurz = viel)"}

N_MIN, N_MAX, DEFAULT_N = 5, 101, 15
P_MIN, P_MAX, DEFAULT_P = 5, 100, 40            # Kantenwahrscheinlichkeit in Prozent
P_STEP = 5
R_MIN, R_MAX, DEFAULT_R = 10, 60, 40            # Reichweite der Karte
R_STEP = 5
SEED_MAX, DEFAULT_SEED = 999999, 1

# Rechengrenzen (Laufzeit je Eingabe; bei Abbruch steht „nicht bestimmt“ statt einer Zahl)
AUFZAEHL_MAX_N = 15       # Aufzählregeln und Facettentest: 16 369 ungerade Mengen bei 15 Knoten
FACETTEN_MAX_N = 15
KLEIN_MAX_RUNDEN, KLEIN_ZEITBUDGET = 1000, 2.5     # Regeln bis 15 Knoten
GROSS_MAX_RUNDEN, GROSS_ZEITBUDGET = 150, 1.0      # Komponentenregel und Padberg–Rao eine je Runde über 15 Knoten
KOMP_AUTOMATISCH_BIS_KANTEN = 600   # darüber läuft die Komponentenregel im Experiment 5 erst auf Wunsch
HAUPT_MAX_RUNDEN, HAUPT_ZEITBUDGET = 500, 6.0      # Padberg–Rao alle je Runde (Hauptansicht)
HILFSGRAPH_MAX_N = 12     # Hilfsgraph und Gomory-Hu-Baum werden nur so weit gezeichnet
ZEICHNE_ALLE_KANTEN_BIS = 600      # darüber werden Kanten mit x = 0 nicht gezeichnet
GEWICHTE_BESCHRIFTEN_BIS = 25      # bis zu dieser Kantenzahl steht an jeder Kante ihr Gewicht
NAMEN_BIS = 31                     # Knotennamen bis zu dieser Knotenzahl

COLOR_KANTE_NULL = "rgba(150,150,150,0.35)"
COLOR_KANTE_EINS = "#2F6B65"
COLOR_KANTE_BRUCH = "#E07B39"
COLOR_KNOTEN = "#4c78a8"
COLOR_MENGE_NEU = "#8E44AD"
COLOR_MENGE_ALT = "#9A9A9A"
COLOR_SCHNITT = "#C0392B"
COLOR_LINIE = "#4c78a8"
COLOR_OPTIMUM = "#2F6B65"

_STANDARD = {"familie": "hantel", "n": DEFAULT_N, "p": DEFAULT_P, "r": DEFAULT_R, "gw": I.EINS, "kw": I.NAEHE, "seed": DEFAULT_SEED}
PRESETS = {
    "Hantel": dict(_STANDARD),
    "Fünf Knoten, alle gleich": {**_STANDARD, "familie": "k5"},
    "Dichter Zufallsgraph (15)": {**_STANDARD, "familie": "gnp", "seed": 3},
    "Karte mit Nähe (15)": {**_STANDARD, "familie": "karte", "seed": 4},
    "Dünner Graph (81)": {**_STANDARD, "familie": "gnp", "n": 81, "p": 5, "gw": I.NAHE_BEIEINANDER, "seed": 7},
    "Bipartit: nichts fehlt": {**_STANDARD, "familie": "bipartit"},
}
PRESET_HELP = {
    "Hantel": "Sechs Knoten, zwei Dreiecke: ohne weitere Ungleichungen setzt das LP die Dreieckskanten auf ½.",
    "Fünf Knoten, alle gleich": "Mit x = ¼ auf allen Kanten sind alle Dreiecksungleichungen erfüllt, und die Summe ist trotzdem 5/2 statt 2: Es fehlt die Ungleichung aller fünf Knoten. Der Löser kann eine andere Ecke zeigen.",
    "Dichter Zufallsgraph (15)": "G(15; 0,4), alle Gewichte 1: die Auswahlregel entscheidet, wie viele Ungleichungen nachgeladen werden.",
    "Karte mit Nähe (15)": "15 Punkte, Reichweite 40, Gewicht Nähe: hier genügt die Ungleichung aller Knoten nicht.",
    "Dünner Graph (81)": "81 Knoten, mittlerer Grad 4, Gewichte 90 bis 110: Trennen ohne Aufzählen.",
    "Bipartit: nichts fehlt": "Zwei Spalten, Kanten nur dazwischen: die Gradschranken genügen für jedes Gewicht.",
}

# In der Messung bleibt die Komponentenregel auf diesem Zufallsgraphen stehen (Experiment 5, Knopf „Beispiel laden“)
BEISPIEL_HAENGT = {**_STANDARD, "familie": "gnp", "n": 15, "p": 25, "gw": I.WEIT, "seed": 139}

REGEL_NAMEN = {
    N.PR_ALLE: "Padberg–Rao, alle je Runde",
    N.PR_EINE: "Padberg–Rao, eine je Runde",
    N.KOMP_ALLE: "Komponentenregel, alle je Runde",
    N.KOMP_EINE: "Komponentenregel, eine je Runde",
    N.KLEINSTE: "Aufzählen: kleinste Menge",
    N.ZUFALL: "Aufzählen: Zufall",
    N.GROESSTE: "Aufzählen: größte Menge",
}
REGEL_BESCHREIBUNG = {
    N.PR_ALLE: "Exakt: der Gomory-Hu-Baum des Hilfsgraphen liefert Schnitte; jede verletzte ungerade Menge daraus kommt in derselben Runde ins LP (Standard).",
    N.PR_EINE: "Wie oben, aber je Runde nur die am stärksten verletzte der gefundenen Mengen (bei Gleichstand die kleinere, dann die kleinsten Knotennummern).",
    N.KOMP_ALLE: "Heuristik: nur die ungeraden Zusammenhangskomponenten der gebrochenen Kanten werden geprüft; alle verletzten kommen ins LP. Findet sie nichts, kann trotzdem etwas verletzt sein.",
    N.KOMP_EINE: "Wie oben, aber je Runde nur die erste verletzte Komponente in Knotenfolge.",
    N.KLEINSTE: "Alle ungeraden Mengen werden geprüft, je Runde kommt die am stärksten verletzte ins LP; bei Gleichstand die kleinste (dann kleinste Bitmaske). Nur bis 15 Knoten.",
    N.ZUFALL: "Wie oben, bei Gleichstand eine zufällige der stärksten (SplitMix64, Zufalls-Seed aus dem Instanz-Seed). Nur bis 15 Knoten.",
    N.GROESSTE: "Wie oben, bei Gleichstand die größte Menge (dann kleinste Bitmaske). Nur bis 15 Knoten.",
}
ZAEHLSTAND_NAMEN = {"bis_wert": "bis der Wert stimmt", "bis_ende": "bis die Regel nichts mehr findet"}
SPALTEN_NAMEN = {**REGEL_NAMEN, "kleinste_facetten": "Aufzählen: kleinste, nur Facettenmengen"}

# Zeilen der vorgerechneten Messreihen (Anzeige)
def zeilen_name(zeile: dict) -> str:
    gewichte = GEWICHTE_NAMEN[zeile["gewichte"]] if "gewichte" in zeile else None
    if zeile["familie"] == "gnp":
        p = zeile.get("param")
        kopf = f"G({zeile['n']}; {str(round(p, 3)).replace('.', ',')})" if p is not None else f"G({zeile['n']}; 4/{zeile['n'] - 1})"
    else:
        kopf = f"Karte, n = {zeile['n']}, Reichweite {zeile['param']}"
    return kopf if gewichte is None else f"{kopf}, Gewichte {gewichte}"
