"""Welche Ungleichungen sind unverzichtbar? Die Regel nach Pulleyblank und Edmonds.

Für x(E[U]) <= (|U| - 1)/2 mit ungerader Menge U: eine eigene Facette ist sie genau dann, wenn |U| >= 3 und der von U induzierte Graph faktorkritisch
(nach Entfernen jedes Knotens gibt es ein perfektes Matching) und 2-knotenzusammenhängend ist. Für die Gradschranke eines Knotens: Grad >= 3, oder
Grad 2 und die beiden Nachbarn sind nicht verbunden (kein Dreieck), oder Grad 1 und der Nachbar hat ebenfalls Grad 1. Knotenmengen sind Bitmasken."""

import mpt_aufzaehlen as AZ

MAX_KNOTEN = 15       # bis hierher werden alle ungeraden Mengen geprüft (16 369 bei 15 Knoten)


def nachbarmasken(n: int, kanten) -> list:
    adj = [0] * n
    for u, v in kanten:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    return adj


def tabelle_perfekter_matchings(n: int, adj) -> bytearray:
    """has[S] = 1, wenn der von S induzierte Graph ein perfektes Matching hat (Rekursion: der kleinste Knoten von S braucht einen Partner)."""
    if n > MAX_KNOTEN:
        raise ValueError(f"nur bis {MAX_KNOTEN} Knoten")
    has = bytearray(1 << n)
    has[0] = 1
    for s in range(1, 1 << n):
        tief = s & -s
        rest = s ^ tief
        partner = rest & adj[tief.bit_length() - 1]
        while partner:
            b = partner & -partner
            if has[rest ^ b]:
                has[s] = 1
                break
            partner ^= b
    return has


def zusammenhaengend(maske: int, adj) -> bool:
    """Ist der von der Maske induzierte Graph zusammenhängend (die leere Menge zählt als zusammenhängend)?"""
    if maske == 0:
        return True
    gesehen = rand = maske & -maske
    while rand:
        neu = 0
        while rand:
            b = rand & -rand
            neu |= adj[b.bit_length() - 1]
            rand ^= b
        rand = neu & maske & ~gesehen
        gesehen |= rand
    return gesehen == maske


def knoten_ohne_perfektes_matching(maske: int, has) -> list:
    """Die Knoten v aus U, nach deren Entfernen U - v kein perfektes Matching hat (leer = faktorkritisch)."""
    return [v for v in sorted(AZ.menge_aus_maske(maske)) if not has[maske ^ (1 << v)]]


def trennende_knoten(maske: int, adj) -> list:
    """Die Knoten v aus U, nach deren Entfernen der Rest nicht zusammenhängt (leer und U zusammenhängend = 2-knotenzusammenhängend)."""
    return [v for v in sorted(AZ.menge_aus_maske(maske)) if not zusammenhaengend(maske ^ (1 << v), adj)]


def ist_faktorkritisch(maske: int, has) -> bool:
    rest = maske
    while rest:
        b = rest & -rest
        if not has[maske ^ b]:
            return False
        rest ^= b
    return True


def ist_zweizusammenhaengend(maske: int, adj) -> bool:
    """Mindestens drei Knoten, zusammenhängend, und nach Entfernen jedes einzelnen Knotens noch zusammenhängend."""
    if maske.bit_count() < 3 or not zusammenhaengend(maske, adj):
        return False
    rest = maske
    while rest:
        b = rest & -rest
        if not zusammenhaengend(maske ^ b, adj):
            return False
        rest ^= b
    return True


def ist_facettenmenge(maske: int, adj, has) -> bool:
    groesse = maske.bit_count()
    return groesse >= 3 and groesse % 2 == 1 and ist_faktorkritisch(maske, has) and ist_zweizusammenhaengend(maske, adj)


def facettenmengen(n: int, kanten) -> list:
    """Alle ungeraden Mengen (als Bitmasken, aufsteigend), deren Ungleichung eine eigene Facette ist."""
    adj = nachbarmasken(n, kanten)
    has = tabelle_perfekter_matchings(n, adj)
    masken, _ = AZ.ungerade_masken(n)
    return [int(m) for m in masken if ist_facettenmenge(int(m), adj, has)]


def gradknoten(n: int, kanten) -> list:
    """Die Knoten, deren Gradschranke x(delta(v)) <= 1 eine eigene Facette ist. Bei einer Einzelkante (Komponente aus zwei Knoten) liefern beide
    Endknoten dieselbe Ungleichung; beide stehen hier."""
    adj = nachbarmasken(n, kanten)
    grad = [a.bit_count() for a in adj]
    ergebnis = []
    for v in range(n):
        nachbarn = [u for u in range(n) if adj[v] >> u & 1]
        if grad[v] >= 3:
            ergebnis.append(v)
        elif grad[v] == 2 and not adj[nachbarn[0]] >> nachbarn[1] & 1:
            ergebnis.append(v)
        elif grad[v] == 1 and grad[nachbarn[0]] == 1:
            ergebnis.append(v)
    return ergebnis
