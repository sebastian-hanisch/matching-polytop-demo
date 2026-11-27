"""Orakel: jede Kernroutine gegen einen anderen Rechenweg.

* Gomory-Hu-Baum gegen die kleinsten Schnitte von networkx (alle Knotenpaare);
* ungerade Schnitte und kleinster Schnitt gegen das Aufzählen aller Knotenmengen (Schwelle 1 und 2);
* Padberg–Rao an LP-Punkten gegen das Aufzählen aller ungeraden Mengen;
* Optimum gegen die Dynamik über Knotenmengen, gegen networkx (Blossom) und gegen das LP mit ALLEN ungeraden Mengen (Satz von Edmonds);
* Facettenregel gegen einen exakten Rangtest mit Brüchen an allen Graphen mit 2 bis 5 Knoten."""

import itertools
from fractions import Fraction

import pytest

import mpt_aufzaehlen as AZ
import mpt_dual as D
import mpt_facetten as FA
import mpt_instanzen as I
import mpt_lp as LP
import mpt_nachladen as N
import mpt_referenz as R
import mpt_trennung as T
from mpt_rng import SplitMix64


def _zufallsnetz(seed):
    rng = SplitMix64(seed)
    n = 2 + rng.below(8)
    werte = (0.0, 0.25, 0.5, 1.0, 1.4, 1.9, 2.5)
    kanten = [(u, v, werte[rng.below(len(werte))] if rng.random() < 0.5 else 0.5 * rng.random())
              for u, v in itertools.combinations(range(n), 2) if rng.random() < 0.55]
    markiert = [rng.below(2) for _ in range(n)]
    if sum(markiert) % 2:
        markiert[0] ^= 1
    return n, kanten, markiert


def test_gomory_hu_gegen_networkx():
    nx = pytest.importorskip("networkx")
    for seed in range(60):
        n, kanten, _ = _zufallsnetz(seed)
        kap = {(u, v): c for u, v, c in kanten}
        eltern, gewichte, _ = T.gomory_hu(n, kap)
        g = nx.Graph()
        g.add_nodes_from(range(n))
        for (u, v), c in kap.items():
            g.add_edge(u, v, capacity=int(round(min(c, T.DECKEL) * T.SKALA)))
        seiten = T.teilbaeume(eltern)
        for a, b in itertools.combinations(range(n), 2):
            im_baum = min(gewichte[i] for i, s in seiten.items() if (a in s) != (b in s))
            assert im_baum == pytest.approx(nx.minimum_cut_value(g, a, b) / T.SKALA, abs=1e-9), (seed, a, b)


@pytest.mark.parametrize("grenze", [1.0, 2.0])
def test_ungerade_schnitte_gegen_das_aufzaehlen(grenze):
    verletzt_gesehen = 0
    for seed in range(150):
        n, kanten, markiert = _zufallsnetz(1000 + seed)

        def wert(s):
            return sum(c for u, v, c in kanten if (u in s) != (v in s))

        alle = [set(s) for k in range(1, n) for s in itertools.combinations(range(n), k)]
        ungerade = [wert(s) for s in alle if sum(markiert[a] for a in s) % 2 == 1]
        bestes = min(ungerade) if ungerade else None
        gefunden = T.ungerade_schnitte(n, kanten, markiert, grenze=grenze)
        if bestes is not None and bestes < grenze - 1e-6:
            verletzt_gesehen += 1
            assert gefunden and gefunden[0][0] == pytest.approx(bestes, abs=1e-6), seed
            for w, s in gefunden:
                assert sum(markiert[a] for a in s) % 2 == 1 and w == pytest.approx(wert(s))
        else:
            assert not gefunden, (seed, gefunden[:2], bestes)
        kleinster = min(wert(s) for s in alle)
        schnitte = T.baumschnitte(n, kanten, grenze=grenze)
        if kleinster < grenze - 1e-6:
            assert min(w for w, _ in schnitte) == pytest.approx(kleinster, abs=1e-6), seed
        else:
            assert all(w >= grenze - 1e-6 for w, _ in schnitte)
    assert verletzt_gesehen >= 40


def _punkte(g, seed):
    """Gebrochene Punkte: LP-Ecken mit zufälligen Gewichten und zufälligen Teilmengen der Ungleichungen."""
    rng = SplitMix64(seed)
    w = [1 + rng.below(9) for _ in range(g.m)]
    masken, _ = AZ.ungerade_masken(g.n)
    for _ in range(3):
        mengen = [AZ.menge_aus_maske(int(masken[rng.below(len(masken))])) for _ in range(rng.below(4))]
        yield LP.loese(g.n, g.kanten, w, mengen)[1]


def test_padberg_rao_findet_die_groesste_verletzung():
    verletzt = 0
    for seed in range(80):
        g = I.gnp(seed, 5 + seed % 7, 0.5, I.EINS)
        aufzaehler = N.Aufzaehler(g.n, g.kanten)
        for x in _punkte(g, seed):
            groesste = float(AZ.verletzungen(g.n, g.kanten, x, aufzaehler.masken, aufzaehler.groessen).max())
            gefunden, _ = N.padberg_rao(g.n, g.kanten, x)
            if groesste > 1e-6:
                verletzt += 1
                assert gefunden and gefunden[0][0] == pytest.approx(groesste, abs=1e-6), (seed, groesste)
                assert all(N.verletzung(g.kanten, x, u) == pytest.approx(v) and len(u) % 2 == 1 for v, u in gefunden)
            else:
                assert not gefunden, (seed, gefunden[:2])
    assert verletzt >= 40


def _optimum_dynamik(g):
    """Bestes Matching durch Dynamik über Knotenmengen (eigener Rechenweg)."""
    gewicht = {e: w for e, w in zip(g.kanten, g.gewichte)}
    bestes = [0] * (1 << g.n)
    for s in range(1, 1 << g.n):
        i = (s & -s).bit_length() - 1
        rest = s & ~(1 << i)
        wert = bestes[rest]
        for j in range(i + 1, g.n):
            if rest >> j & 1 and (i, j) in gewicht:
                wert = max(wert, bestes[rest & ~(1 << j)] + gewicht[(i, j)])
        bestes[s] = wert
    return bestes[-1]


def _graphen(anzahl):
    for seed in range(anzahl):
        if seed % 3 == 2:
            yield I.karte(seed, 5 + seed % 8, 45, I.NAEHE)
        else:
            yield I.gnp(seed, 5 + seed % 8, (0.25, 0.4, 0.7)[seed % 3], I.GEWICHTE_GNP[seed % 3])


def test_optimum_gegen_dynamik_und_satz_von_edmonds_und_nachladen():
    for i, g in enumerate(_graphen(60)):
        beste = _optimum_dynamik(g)
        assert R.optimum_milp(g.n, g.kanten, g.gewichte)[0] == beste, i
        alle = [AZ.menge_aus_maske(int(m)) for m in AZ.ungerade_masken(g.n)[0]]
        wert, x = LP.loese(g.n, g.kanten, g.gewichte, alle)
        assert wert == pytest.approx(beste, abs=1e-6) and LP.ist_ganzzahlig(x), i
        for regel in (N.PR_ALLE, N.PR_EINE, N.KLEINSTE, N.ZUFALL, N.GROESSTE):
            lauf = N.lauf(g.n, g.kanten, g.gewichte, regel, rng=SplitMix64(i))
            assert lauf.wert == pytest.approx(beste, abs=1e-6) and LP.ist_ganzzahlig(lauf.x), (i, regel)


def test_optimum_gegen_blossom_aus_networkx():
    nx = pytest.importorskip("networkx")
    for seed in range(40):
        g = I.gnp(seed, 20 + seed % 20, 0.15, I.WEIT)
        graph = nx.Graph()
        for (u, v), w in zip(g.kanten, g.gewichte):
            graph.add_edge(u, v, weight=w)
        erwartet = sum(graph[u][v]["weight"] for u, v in nx.max_weight_matching(graph))
        assert R.optimum_milp(g.n, g.kanten, g.gewichte)[0] == erwartet, seed
        lauf = N.lauf(g.n, g.kanten, g.gewichte, N.PR_ALLE)
        assert lauf.wert == pytest.approx(erwartet, abs=1e-5) and LP.ist_ganzzahlig(lauf.x), seed


# --- Facettenregel gegen exakten Rangtest -----------------------------------------------------------------------------------------------------

def _rang(zeilen):
    zeilen = [[Fraction(a) for a in z] for z in zeilen]
    r = 0
    if not zeilen:
        return 0
    for c in range(len(zeilen[0])):
        p = next((i for i in range(r, len(zeilen)) if zeilen[i][c] != 0), None)
        if p is None:
            continue
        zeilen[r], zeilen[p] = zeilen[p], zeilen[r]
        for i in range(r + 1, len(zeilen)):
            if zeilen[i][c] != 0:
                f = zeilen[i][c] / zeilen[r][c]
                zeilen[i] = [a - f * b for a, b in zip(zeilen[i], zeilen[r])]
        r += 1
    return r


def _ist_facette(punkte, a, b):
    werte = [sum(x * y for x, y in zip(a, p)) for p in punkte]
    assert max(werte) <= b
    straff = [p for p, v in zip(punkte, werte) if v == b]
    return bool(straff) and _rang([[x - y for x, y in zip(p, straff[0])] for p in straff[1:]]) == len(a) - 1


def test_facettenregel_an_allen_graphen_bis_fuenf_knoten():
    nx = pytest.importorskip("networkx")
    graphen = [g for g in nx.graph_atlas_g() if 2 <= g.number_of_nodes() <= 5 and g.number_of_edges()]
    assert len(graphen) == 1 + 3 + 10 + 33
    for graph in graphen:
        n = graph.number_of_nodes()
        kanten = tuple(sorted(tuple(sorted(e)) for e in graph.edges()))
        m = len(kanten)
        punkte = [[1 if j in s else 0 for j in range(m)] for s in D.alle_matchings(kanten)]
        gradzeilen = {}
        for v in range(n):
            zeile = tuple(1 if v in e else 0 for e in kanten)
            if any(zeile):
                facette = _ist_facette(punkte, zeile, 1)
                assert facette == (v in FA.gradknoten(n, kanten)), (kanten, v)
                gradzeilen[zeile] = facette
        regel = set(FA.facettenmengen(n, kanten))
        for k in (3, 5):
            for u in itertools.combinations(range(n), k):
                zeile = tuple(1 if (a in u and b in u) else 0 for a, b in kanten)
                facette = any(zeile) and _ist_facette(punkte, zeile, k // 2)
                if sum(1 << v for v in u) in regel:
                    assert facette, (kanten, u)
                else:
                    assert not facette or (k == 3 and gradzeilen.get(zeile)), (kanten, u)
        for j in range(m):
            assert _ist_facette(punkte, [-1 if i == j else 0 for i in range(m)], 0)


def test_werkzeug_der_vollen_pruefung_stimmt_mit_dem_bruchrechnen():
    """Der ganzzahlige Rang im Tabellenwerkzeug (für alle Graphen bis 7 Knoten) gegen den Rang mit Brüchen."""
    import mpt_make_tables as W

    rng = SplitMix64(5)
    for _ in range(300):
        zeilen = [[rng.below(3) - 1 for _ in range(6)] for _ in range(1 + rng.below(8))]
        assert W.rang_ganzzahlig(zeilen, 6) == _rang(zeilen)
    zaehlung = W.pruefe_facettenregel(6, I.hantel().kanten, 1)
    assert zaehlung == {"pruefungen": 7 + 6 + 26, "ungerade_mengen": 26, "facettenmengen": 2}
