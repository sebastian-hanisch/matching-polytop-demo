"""Eigenschaften, die für jede Instanz gelten müssen (je 30 bis 40 feste Zufallsinstanzen)."""

import pytest

import mpt_aufzaehlen as AZ
import mpt_dual as D
import mpt_facetten as FA
import mpt_instanzen as I
import mpt_lp as LP
import mpt_nachladen as N
import mpt_referenz as R
from mpt_rng import SplitMix64


def _graphen(anzahl=36, n_max=11):
    for seed in range(anzahl):
        n = 5 + seed % (n_max - 4)
        if seed % 4 == 3:
            yield seed, I.karte(seed, n, 45, I.NAEHE)
        else:
            yield seed, I.gnp(seed, n, (0.3, 0.5, 0.8)[seed % 3], I.GEWICHTE_GNP[(seed // 3) % 3])


@pytest.mark.parametrize("regel", N.REGELN)
def test_keine_nachgeladene_ungleichung_schneidet_ein_matching_ab_und_der_wert_faellt_monoton(regel):
    for seed, g in _graphen(24, 9):
        lauf = N.lauf(g.n, g.kanten, g.gewichte, regel, rng=SplitMix64(seed))
        werte = [s.wert for s in lauf.schritte]
        assert all(b <= a + 1e-7 for a, b in zip(werte, werte[1:])), seed
        for menge in lauf.mengen:
            grenze = (len(menge) - 1) // 2
            for matching in D.alle_matchings(g.kanten):
                assert sum(1 for j in matching if set(g.kanten[j]) <= menge) <= grenze, (seed, menge)
        assert len(set(lauf.mengen)) == len(lauf.mengen)                       # nie dieselbe Ungleichung zweimal


def test_exakte_trennung_endet_ganzzahlig_und_optimal():
    for seed, g in _graphen():
        opt = R.optimum_milp(g.n, g.kanten, g.gewichte)[0]
        lauf = N.lauf(g.n, g.kanten, g.gewichte, N.PR_ALLE)
        assert lauf.status == "fertig" and LP.ist_ganzzahlig(lauf.x) and lauf.wert == pytest.approx(opt, abs=1e-5), seed
        assert R.auswahl_aus_loesung(g.n, g.kanten, lauf.x) is not None


def test_gewichte_mal_konstante_skaliert_das_optimum_und_endet_wieder_ganzzahlig():
    for seed, g in _graphen(20):
        a = N.lauf(g.n, g.kanten, g.gewichte, N.PR_ALLE)
        b = N.lauf(g.n, g.kanten, [7 * w for w in g.gewichte], N.PR_ALLE)
        assert b.wert == pytest.approx(7 * a.wert, abs=1e-4) and LP.ist_ganzzahlig(b.x), seed
        assert b.schritte[0].wert == pytest.approx(7 * a.schritte[0].wert, abs=1e-6)


def test_bipartite_graphen_brauchen_keine_ungleichung_und_haben_keine_facettenmenge():
    for seed in range(30):
        rng = SplitMix64(seed)
        links, rechts = 2 + rng.below(4), 2 + rng.below(4)
        kanten = tuple((u, links + v) for u in range(links) for v in range(rechts) if rng.random() < 0.7)
        if not kanten:
            continue
        w = [1 + rng.below(20) for _ in kanten]
        n = links + rechts
        wert, _ = LP.loese(n, kanten, w)
        assert wert == pytest.approx(R.optimum_milp(n, kanten, w)[0], abs=1e-6), seed
        assert FA.facettenmengen(n, kanten) == []


def test_ohne_facettenmengen_ist_der_graph_bipartit():
    def bipartit(n, kanten):
        farbe = {}
        nachbarn = [[v for e in kanten for u, v in (e, e[::-1]) if u == a] for a in range(n)]
        for start in range(n):
            if start in farbe:
                continue
            farbe[start], stapel = 0, [start]
            while stapel:
                a = stapel.pop()
                for b in nachbarn[a]:
                    if b not in farbe:
                        farbe[b] = 1 - farbe[a]
                        stapel.append(b)
                    elif farbe[b] == farbe[a]:
                        return False
        return True

    for seed in range(120):
        g = I.gnp(seed, 3 + seed % 8, 0.25, I.EINS)
        assert (not FA.facettenmengen(g.n, g.kanten)) == bipartit(g.n, g.kanten), seed


def test_umnummerieren_aendert_wert_optimum_und_facettenzahl_nicht():
    for seed, g in _graphen(20):
        perm = list(range(g.n))
        SplitMix64(seed + 99).shuffle(perm)
        paare = sorted((tuple(sorted((perm[u], perm[v]))), w) for (u, v), w in zip(g.kanten, g.gewichte))
        kanten, w = [p for p, _ in paare], [x for _, x in paare]
        assert LP.loese(g.n, kanten, w)[0] == pytest.approx(LP.loese(g.n, g.kanten, g.gewichte)[0], abs=1e-6)
        assert R.optimum_milp(g.n, kanten, w)[0] == R.optimum_milp(g.n, g.kanten, g.gewichte)[0]
        assert len(FA.facettenmengen(g.n, kanten)) == len(FA.facettenmengen(g.n, g.kanten))


def test_nur_die_facettenzeilen_beschreiben_dieselbe_huelle():
    for seed in range(30):
        g = I.gnp(seed, 6 + seed % 4, 0.5, I.EINS)
        mengen = [AZ.menge_aus_maske(m) for m in FA.facettenmengen(g.n, g.kanten)]
        rng = SplitMix64(seed + 7)
        for _ in range(5):
            w = [rng.below(15) for _ in range(g.m)]
            assert LP.loese(g.n, g.kanten, w, mengen)[0] == pytest.approx(R.optimum_milp(g.n, g.kanten, w)[0], abs=1e-6), seed


def test_alle_grad_lp_ecken_sind_in_den_stichproben_halbzahlig():
    for seed, g in _graphen(36, 15):
        assert LP.ist_halbzahlig(LP.loese(g.n, g.kanten, g.gewichte)[1]), seed
