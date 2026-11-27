"""Instanzen: Graphen mit ganzzahligen Gewichten und fester Zeichenlage.

Zwei Zufallsfamilien (Zufall nur über SplitMix64 aus mpt_rng.py) und drei feste Graphen. Jede Instanz hat feste Knotenlagen, damit sie in allen
Ansichten gleich gezeichnet wird. „Knoten“ meint hier immer die Knoten des Graphen."""

import itertools
from dataclasses import dataclass
from math import cos, isqrt, pi, sin

from mpt_rng import SplitMix64

# Gewichtsarten
EINS, NAHE_BEIEINANDER, WEIT, NAEHE = "eins", "90-110", "1-100", "naehe"
GEWICHTE_GNP = (EINS, NAHE_BEIEINANDER, WEIT)
GEWICHTE_KARTE = (EINS, NAEHE)


@dataclass(frozen=True)
class Graph:
    n: int
    kanten: tuple          # ((u, v), ...) mit u < v, in fester Reihenfolge
    gewichte: tuple        # ganze Zahlen >= 1, je Kante
    lage: tuple            # ((x, y), ...) je Knoten, nur zum Zeichnen (bei der Karte zugleich die Punkte)
    namen: tuple           # Beschriftung je Knoten

    @property
    def m(self) -> int:
        return len(self.kanten)


def _kreis(n: int, radius: float = 50.0) -> tuple:
    """n Punkte gleichmäßig auf einem Kreis, der erste oben, im Uhrzeigersinn."""
    return tuple((round(50 + radius * sin(2 * pi * i / n), 3), round(50 + radius * cos(2 * pi * i / n), 3)) for i in range(n))


def _nummern(n: int) -> tuple:
    return tuple(str(i + 1) for i in range(n))


def ziehe_gewichte(rng: SplitMix64, anzahl: int, art: str) -> list:
    """Gewichte in Kantenreihenfolge: „eins“ (alle 1), „90-110“ (90 + below(21)) oder „1-100“ (1 + below(100))."""
    if art == EINS:
        return [1] * anzahl
    if art == NAHE_BEIEINANDER:
        return [90 + rng.below(21) for _ in range(anzahl)]
    if art == WEIT:
        return [1 + rng.below(100) for _ in range(anzahl)]
    raise ValueError(art)


def gnp(seed: int, n: int, p: float, gewichtsart: str) -> Graph:
    """Zufallsgraph G(n, p): Paare u < v in fester Reihenfolge, Kante wenn random() < p; bei weniger als 2 Kanten wird mit demselben Strom neu
    gezogen. Danach die Gewichte in Kantenreihenfolge."""
    if n < 3 or not 0 < p <= 1:
        raise ValueError("n >= 3 und 0 < p <= 1")
    rng = SplitMix64(seed)
    while True:
        kanten = [e for e in itertools.combinations(range(n), 2) if rng.random() < p]
        if len(kanten) >= 2:
            break
    return Graph(n, tuple(kanten), tuple(ziehe_gewichte(rng, len(kanten), gewichtsart)), _kreis(n), _nummern(n))


def naehe_gewicht(reichweite: int, abstand_quadrat: int) -> int:
    """Gewicht „Nähe“ = 1 + Reichweite - aufgerundeter Abstand (ganzzahlig, mindestens 1 für Abstand <= Reichweite)."""
    r = isqrt(abstand_quadrat)
    return 1 + reichweite - (r + (r * r < abstand_quadrat))


def karte(seed: int, n: int, reichweite: int, gewichtsart: str) -> Graph:
    """Karte: n Punkte, je x = below(101) und y = below(101); Kante, wenn der Abstand höchstens die Reichweite ist (verglichen in Quadraten).
    Bei weniger als 2 Kanten wird mit demselben Strom neu gezogen. Gewichte „eins“ oder „naehe“. Ausgedachtes Modell, keine echten Daten."""
    if n < 3 or reichweite < 1:
        raise ValueError("n >= 3 und reichweite >= 1")
    if gewichtsart not in GEWICHTE_KARTE:
        raise ValueError(gewichtsart)
    rng = SplitMix64(seed)
    while True:
        punkte = [(rng.below(101), rng.below(101)) for _ in range(n)]
        kanten, gewichte = [], []
        for u, v in itertools.combinations(range(n), 2):
            d2 = (punkte[u][0] - punkte[v][0]) ** 2 + (punkte[u][1] - punkte[v][1]) ** 2
            if d2 <= reichweite * reichweite:
                kanten.append((u, v))
                gewichte.append(1 if gewichtsart == EINS else naehe_gewicht(reichweite, d2))
        if len(kanten) >= 2:
            return Graph(n, tuple(kanten), tuple(gewichte), tuple(punkte), _nummern(n))


# --- feste Graphen -------------------------------------------------------------------------------------------------------------------------

def hantel() -> Graph:
    """Zwei Dreiecke abc und def (Gewicht 2 je Kante), verbunden durch cd (Gewicht 1)."""
    kanten = ((0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5))
    lage = ((10, 75), (10, 25), (35, 50), (65, 50), (90, 75), (90, 25))
    return Graph(6, kanten, (2, 2, 2, 1, 2, 2, 2), lage, ("a", "b", "c", "d", "e", "f"))


def k5() -> Graph:
    """Fünf Knoten, alle Paare verbunden, alle Gewichte 1."""
    kanten = tuple(itertools.combinations(range(5), 2))
    return Graph(5, kanten, (1,) * 10, _kreis(5), ("a", "b", "c", "d", "e"))


def bipartit() -> Graph:
    """Fester bipartiter Graph mit zwei Spalten zu je fünf Knoten (ungleiche Gewichte): hier reichen die Gradschranken für jedes Gewicht."""
    paare = ((0, 5), (0, 6), (1, 5), (1, 7), (2, 6), (2, 7), (2, 8), (3, 7), (3, 9), (4, 8), (4, 9), (1, 6))
    gewichte = (7, 4, 6, 5, 8, 3, 6, 4, 7, 5, 6, 9)
    lage = tuple((20, 90 - 20 * i) for i in range(5)) + tuple((80, 90 - 20 * i) for i in range(5))
    return Graph(10, paare, gewichte, lage, ("L1", "L2", "L3", "L4", "L5", "R1", "R2", "R3", "R4", "R5"))


FESTE = {"hantel": hantel, "k5": k5, "bipartit": bipartit}
