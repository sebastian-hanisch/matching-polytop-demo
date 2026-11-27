"""Trennen durch Aufzählen aller ungeraden Mengen (Knotenmengen als Bitmasken); nur für kleine Graphen."""

import numpy as np

TOL = 1e-6            # verletzt heißt: Verletzung > TOL
GLEICH_TOL = 1e-7     # so nah an der größten Verletzung gilt als Gleichstand
MAX_KNOTEN = 20       # darüber wird nicht aufgezählt (2^20 Teilmengen)


def popzahlen(n: int):
    """Zahl der Knoten je Bitmaske 0 .. 2^n - 1."""
    if n > MAX_KNOTEN:
        raise ValueError(f"Aufzählen nur bis {MAX_KNOTEN} Knoten")
    z = np.zeros(1 << n, dtype=np.int8)
    for v in range(n):
        z[1 << v: 2 << v] = z[:1 << v] + 1
    return z


def summen_innen(n: int, kanten, x):
    """x(E[U]) für alle Bitmasken U, durch Verdoppeln: die Masken mit höchstem Knoten v sind eine Maske darunter plus v."""
    gewicht = np.zeros((n, n))
    for (u, v), wert in zip(kanten, x):
        gewicht[u, v] = gewicht[v, u] = wert
    summe = np.zeros(1 << n)
    for v in range(n):
        zu_v = np.zeros(1 << v)
        for u in range(v):
            zu_v[1 << u: 2 << u] = zu_v[:1 << u] + gewicht[v, u]
        summe[1 << v: 2 << v] = summe[:1 << v] + zu_v
    return summe


def ungerade_masken(n: int):
    """Alle ungeraden Mengen mit mindestens drei Knoten: (Masken aufsteigend, Knotenzahl je Maske)."""
    z = popzahlen(n)
    masken = np.flatnonzero((z % 2 == 1) & (z >= 3))
    return masken, z[masken].astype(int)


def anzahl_ungerader_mengen(n: int) -> int:
    """Zahl der ungeraden Mengen mit mindestens drei Knoten: 2^(n-1) - n (für n >= 1)."""
    return 2 ** (n - 1) - n if n >= 1 else 0


def verletzungen(n: int, kanten, x, masken, groessen):
    """x(E[U]) - (|U| - 1) / 2 für die gegebenen Masken."""
    return summen_innen(n, kanten, x)[masken] - (groessen - 1) / 2


def menge_aus_maske(maske: int) -> frozenset:
    return frozenset(i for i in range(int(maske).bit_length()) if int(maske) >> i & 1)


def maske_aus_menge(menge) -> int:
    return sum(1 << v for v in menge)


def staerkste_menge(masken, groessen, verletzung, wahl: str, rng=None):
    """Die am stärksten verletzte ungerade Menge oder None. Gleichstand (Abstand unter GLEICH_TOL): „kleinste“ bzw. „groesste“ Menge, dann die
    kleinste Bitmaske; „zufall“ zieht mit dem übergebenen SplitMix64-Generator unter den Gleichstehenden."""
    if len(masken) == 0:
        return None
    bestes = verletzung.max()
    if bestes <= TOL:
        return None
    kandidaten = np.flatnonzero(verletzung >= bestes - GLEICH_TOL)
    if wahl == "kleinste":
        i = kandidaten[np.argmin(groessen[kandidaten])]
    elif wahl == "groesste":
        i = kandidaten[np.argmax(groessen[kandidaten])]
    elif wahl == "zufall":
        if rng is None:
            raise ValueError("für die Zufallswahl wird ein Generator gebraucht")
        i = kandidaten[rng.below(len(kandidaten))]
    else:
        raise ValueError(wahl)
    return menge_aus_maske(masken[i])
