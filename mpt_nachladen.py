"""Nachladen: LP lösen, verletzte Ungleichungen ungerader Mengen suchen (trennen), zufügen, wiederholen.

Drei Arten zu trennen: Aufzählen (mpt_aufzaehlen.py), Padberg–Rao über das gemeinsame Trennverfahren (mpt_trennung.py) und die Komponentenregel.
Hier liegen der Hilfsgraph des Matchings, die Komponentenregel, die Auswahlregeln und der Lauf."""

import time
from dataclasses import dataclass

import mpt_aufzaehlen as AZ
import mpt_lp as LP
import mpt_trennung as T

PR_ALLE, PR_EINE, KOMP_ALLE, KOMP_EINE = "pr_alle", "pr_eine", "komp_alle", "komp_eine"
KLEINSTE, ZUFALL, GROESSTE = "kleinste", "zufall", "groesste"
AUFZAEHL_REGELN = (KLEINSTE, ZUFALL, GROESSTE)
REGELN = (PR_ALLE, PR_EINE, KOMP_ALLE, KOMP_EINE, KLEINSTE, ZUFALL, GROESSTE)

VERLETZT_TOL = 1e-6     # eine Ungleichung gilt als verletzt, wenn x(E[U]) - (|U| - 1)/2 > VERLETZT_TOL
WERT_TOL = 1e-5         # „der Wert stimmt“: LP-Wert <= Optimum + WERT_TOL


def hilfsgraph_matching(n: int, kanten, x):
    """Hilfsgraph des Matchings: Zusatzknoten z = n mit einer Kante (v, z) der Kapazität 1 - x(delta(v)) je Knoten; markiert sind alle Knoten,
    z nur bei ungeradem n. Für ungerades U gilt x(E[U]) - (|U| - 1)/2 = (1 - Kapazität des Schnitts um U) / 2.
    Liefert (Knotenzahl n + 1, Kantenliste mit Kapazitäten, Markierung)."""
    grad = [0.0] * n
    kapazitaeten = []
    for (u, v), wert in zip(kanten, x):
        grad[u] += wert
        grad[v] += wert
        if wert > T.NULL:
            kapazitaeten.append((u, v, float(wert)))
    kapazitaeten += [(v, n, max(0.0, 1.0 - grad[v])) for v in range(n)]
    return n + 1, kapazitaeten, [1] * n + [n % 2]


def verletzung(kanten, x, menge) -> float:
    """x(E[U]) - (|U| - 1)/2."""
    m = set(menge)
    return float(sum(wert for (u, v), wert in zip(kanten, x) if u in m and v in m)) - (len(m) - 1) / 2


def padberg_rao(n: int, kanten, x):
    """Verletzte ungerade Mengen aus den Schnitten des Gomory-Hu-Baums des Hilfsgraphen. Liefert (Liste (Verletzung, U) mit der stärksten zuerst,
    Zahl der geprüften Baumschnitte)."""
    anzahl, kapazitaeten, markiert = hilfsgraph_matching(n, kanten, x)
    schnitte = T.baumschnitte(anzahl, kapazitaeten)
    ergebnis = []
    for _, seite in T.filtere_ungerade(schnitte, markiert):
        u = seite if n not in seite else frozenset(range(anzahl)) - seite       # die Seite ohne den Zusatzknoten
        v = verletzung(kanten, x, u)
        if len(u) >= 3 and len(u) % 2 == 1 and v > VERLETZT_TOL / 2:
            ergebnis.append((v, frozenset(u)))
    return ergebnis, len(schnitte)


def gebrochene_komponenten(n: int, kanten, x) -> list:
    """Zusammenhangskomponenten des Graphen der gebrochenen Kanten (0 < x < 1), in Knotenfolge (nach dem kleinsten Knoten)."""
    kopf = list(range(n))

    def wurzel(a):
        while kopf[a] != a:
            kopf[a] = kopf[kopf[a]]
            a = kopf[a]
        return a

    beruehrt = set()
    for (u, v), wert in zip(kanten, x):
        if VERLETZT_TOL < wert < 1 - VERLETZT_TOL:
            kopf[wurzel(u)] = wurzel(v)
            beruehrt |= {u, v}
    komponenten = {}
    for v in sorted(beruehrt):
        komponenten.setdefault(wurzel(v), []).append(v)
    return [frozenset(c) for c in komponenten.values()]


def komponentenregel(n: int, kanten, x) -> list:
    """Heuristik: Kandidaten sind nur die ungeraden Komponenten (mindestens 3 Knoten) der gebrochenen Kanten; zurück kommen die verletzten, in
    Knotenfolge. Findet sie nichts, kann trotzdem eine Ungleichung verletzt sein."""
    ergebnis = []
    for c in gebrochene_komponenten(n, kanten, x):
        if len(c) % 2 == 1 and len(c) >= 3:
            v = verletzung(kanten, x, c)
            if v > VERLETZT_TOL:
                ergebnis.append((v, c))
    return ergebnis


@dataclass(frozen=True)
class Schritt:
    neu: tuple           # die in diesem Schritt zugefügten Mengen (im ersten Schritt leer)
    wert: float          # LP-Wert danach
    x: tuple             # Ecke danach


@dataclass(frozen=True)
class Lauf:
    regel: str
    schritte: tuple      # Schritt 0: nur Gradschranken
    status: str          # "fertig" (die Regel findet nichts mehr) oder "abgebrochen" (Runden- oder Zeitgrenze)
    geprueft: int        # Zahl der geprüften Baumschnitte bzw. Mengen über alle Trennungen

    @property
    def runden(self) -> int:
        return len(self.schritte) - 1

    @property
    def mengen(self) -> tuple:
        return tuple(m for s in self.schritte for m in s.neu)

    @property
    def anzahl(self) -> int:
        return sum(len(s.neu) for s in self.schritte)

    @property
    def wert(self) -> float:
        return self.schritte[-1].wert

    @property
    def x(self) -> tuple:
        return self.schritte[-1].x

    def bis_zum_wert(self, optimum):
        """(Runden, Ungleichungen), bis der LP-Wert höchstens `optimum` ist; None, wenn er das nie wird oder das Optimum unbekannt ist."""
        if optimum is None:
            return None
        summe = 0
        for r, s in enumerate(self.schritte):
            summe += len(s.neu)
            if s.wert <= optimum + WERT_TOL:
                return r, summe
        return None


class Aufzaehler:
    """Die ungeraden Mengen eines Graphen, einmal vorbereitet (nur die Masken und Größen)."""

    def __init__(self, n: int, kanten, nur_masken=None):
        self.n, self.kanten = n, kanten
        self.masken, self.groessen = AZ.ungerade_masken(n)
        if nur_masken is not None:
            import numpy as np

            behalten = np.isin(self.masken, np.array(sorted(nur_masken), dtype=np.int64))
            self.masken, self.groessen = self.masken[behalten], self.groessen[behalten]

    def waehle(self, x, wahl: str, rng=None):
        v = AZ.verletzungen(self.n, self.kanten, x, self.masken, self.groessen)
        return AZ.staerkste_menge(self.masken, self.groessen, v, wahl, rng)


def trenne(regel: str, n: int, kanten, x, aufzaehler=None, rng=None):
    """Eine Trennung nach der Auswahlregel: (Liste der neuen Mengen, Zahl der geprüften Kandidaten)."""
    if regel in (PR_ALLE, PR_EINE):
        gefunden, geprueft = padberg_rao(n, kanten, x)
        if regel == PR_EINE:    # Gleichstand: die kleinere Menge U selbst (die Baumschnitt-Seite kann den Zusatzknoten enthalten und ist dann das Gegenstück)
            gefunden = sorted(gefunden, key=lambda t: (-round(t[0], 7), len(t[1]), sorted(t[1])))
        mengen = [u for _, u in gefunden]
        return (mengen[:1] if regel == PR_EINE else mengen), geprueft
    if regel in (KOMP_ALLE, KOMP_EINE):
        mengen = [u for _, u in komponentenregel(n, kanten, x)]
        return (mengen[:1] if regel == KOMP_EINE else mengen), len(gebrochene_komponenten(n, kanten, x))
    if regel in AUFZAEHL_REGELN:
        if aufzaehler is None:
            aufzaehler = Aufzaehler(n, kanten)
        u = aufzaehler.waehle(x, regel, rng)
        return ([] if u is None else [u]), len(aufzaehler.masken)
    raise ValueError(regel)


def lauf(n: int, kanten, gewichte, regel: str, rng=None, aufzaehler=None, max_runden: int = 2000, zeitbudget=None) -> Lauf:
    """Nachladen, bis die Regel nichts Verletztes mehr findet. Bei mehr als `max_runden` Runden oder über `zeitbudget` Sekunden: status
    „abgebrochen“ (dann ist die Zahl der Ungleichungen nicht bestimmt)."""
    if regel in AUFZAEHL_REGELN and aufzaehler is None:
        aufzaehler = Aufzaehler(n, kanten)
    start = time.perf_counter()
    wert, x = LP.loese(n, kanten, gewichte)
    schritte = [Schritt((), wert, tuple(x))]
    mengen, bekannt = [], set()
    geprueft = 0
    status = "fertig"
    while True:
        neu, k = trenne(regel, n, kanten, x, aufzaehler, rng)
        geprueft += k
        neu = [u for u in neu if u not in bekannt]
        if not neu:
            break
        if len(schritte) - 1 >= max_runden or (zeitbudget is not None and time.perf_counter() - start > zeitbudget):
            status = "abgebrochen"
            break
        mengen += neu
        bekannt.update(neu)
        wert, x = LP.loese(n, kanten, gewichte, mengen)
        schritte.append(Schritt(tuple(neu), wert, tuple(x)))
    return Lauf(regel, tuple(schritte), status, geprueft)


def noch_verletzt(n: int, kanten, x):
    """Die stärkste noch verletzte Ungleichung an x (exakt über Padberg–Rao) oder None."""
    gefunden, _ = padberg_rao(n, kanten, x)
    return gefunden[0] if gefunden else None
