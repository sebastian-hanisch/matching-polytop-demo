"""Randfälle: eine Kante, isolierte Knoten, unzusammenhängend, gerade und ungerade Knotenzahl, gleiche Gewichte, Grenzen der Regler."""

import pytest

import mpt_aufzaehlen as AZ
import mpt_constants as C
import mpt_evaluation as E
import mpt_facetten as FA
import mpt_instanzen as I
import mpt_lp as LP
import mpt_nachladen as N
import mpt_referenz as R
import mpt_trennung as T


def test_eine_einzige_kante():
    for regel in N.REGELN:
        lauf = N.lauf(2, [(0, 1)], [3], regel, rng=I.SplitMix64(1))
        assert lauf.anzahl == 0 and lauf.wert == pytest.approx(3) and LP.ist_ganzzahlig(lauf.x), regel
    assert FA.facettenmengen(2, [(0, 1)]) == [] and FA.gradknoten(2, [(0, 1)]) == [0, 1]
    assert AZ.anzahl_ungerader_mengen(2) == 0


def test_isolierte_knoten_stoeren_nicht():
    kanten = [(0, 1), (1, 2), (0, 2)]                   # Dreieck, Knoten 3 bis 6 isoliert
    lauf = N.lauf(7, kanten, [1, 1, 1], N.PR_ALLE)
    assert lauf.wert == pytest.approx(1) and LP.ist_ganzzahlig(lauf.x)
    assert [AZ.menge_aus_maske(m) for m in FA.facettenmengen(7, kanten)] == [{0, 1, 2}]


def test_unzusammenhaengend_mit_zwei_ungeraden_kreisen():
    kanten = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (5, 6), (6, 7), (3, 7)]     # Dreieck und Fünfeck
    lauf = N.lauf(8, kanten, [1] * 8, N.PR_ALLE)
    assert lauf.schritte[0].wert == pytest.approx(4.0) and lauf.wert == pytest.approx(3.0) and LP.ist_ganzzahlig(lauf.x)


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_vollstaendiger_graph_gleiche_gewichte(n):
    g = I.gnp(1, n, 1.0, I.EINS)
    assert g.m == n * (n - 1) // 2
    lauf = N.lauf(g.n, g.kanten, g.gewichte, N.PR_ALLE)
    assert lauf.schritte[0].wert == pytest.approx(n / 2) and lauf.wert == pytest.approx(n // 2)
    assert R.optimum_milp(g.n, g.kanten, g.gewichte)[0] == n // 2
    # bei geradem n gibt es keine Wertlücke, bei ungeradem n genau 1/2
    assert (lauf.schritte[0].wert - lauf.wert) == pytest.approx(0.5 * (n % 2))


def test_hilfsgraph_bei_ueberschreitung_klemmt_bei_null():
    # Rundungsfehler können x(delta(v)) minimal über 1 heben: die Kapazität zu z bleibt dann 0
    _, caps, _ = N.hilfsgraph_matching(2, [(0, 1)], [1 + 1e-12])
    assert min(c for _, _, c in caps) == 0.0


def test_matching_eines_ganzzahligen_punkts_ohne_menge():
    assert N.padberg_rao(4, [(0, 1), (2, 3)], [1.0, 1.0])[0] == []


def test_kapazitaet_knapp_unter_eins_wird_nicht_zusammengezogen():
    anzahl, _, _ = T.zusammenziehen(2, [(0, 1, 1 - 1e-7)])
    assert anzahl == 2
    anzahl, _, _ = T.zusammenziehen(2, [(0, 1, 1 - 1e-12)])
    assert anzahl == 1


def test_verletzt_erst_ueber_der_toleranz():
    kanten = [(0, 1), (0, 2), (1, 2)]
    assert N.padberg_rao(3, kanten, [1 / 3 + 1e-8] * 3)[0] == []
    assert N.padberg_rao(3, kanten, [1 / 3 + 1e-3] * 3)[0]


@pytest.mark.parametrize("s", [
    E.Settings("gnp", C.N_MIN, C.P_MIN, gw=I.EINS, seed=0),
    E.Settings("gnp", C.N_MIN, C.P_MAX, gw=I.WEIT, seed=C.SEED_MAX),
    E.Settings("gnp", C.N_MAX, C.P_MIN, gw=I.NAHE_BEIEINANDER, seed=3),
    E.Settings("karte", C.N_MIN, r=C.R_MIN, kw=I.NAEHE, seed=5),
    E.Settings("karte", C.N_MIN, r=C.R_MAX, kw=I.EINS, seed=6),
    E.Settings("karte", C.N_MAX, r=C.R_MIN, kw=I.EINS, seed=7),
])
def test_analyse_an_den_raendern(s):
    a = E.analyse(s)
    assert not a.fehler and a.optimum is not None and a.lauf.status == "fertig"
    assert a.lauf.wert == pytest.approx(a.optimum, abs=1e-5) and a.grad_wert >= a.optimum - 1e-6


def test_groesste_instanz_endet_mit_padberg_rao():
    """Laufzeit am Reglermaximum: großzügige Zeitgrenze im Lauf selbst; hier nur, dass der Lauf fertig wird (kein Zeitvergleich)."""
    a = E.analyse(E.Settings("gnp", C.N_MAX, C.P_MAX, gw=I.EINS, seed=1))
    assert a.lauf.status == "fertig" and a.optimum == 50 and not a.fehler


def test_aufzaehlregeln_nur_klein():
    g = I.gnp(1, 16, 0.3, I.EINS)
    with pytest.raises(ValueError):
        E.regel_lauf(g, N.KLEINSTE, 1)
    assert E.regeln_fuer(g) == (N.PR_ALLE, N.PR_EINE, N.KOMP_ALLE, N.KOMP_EINE)
    assert E.regeln_fuer(I.gnp(1, 15, 0.3, I.EINS)) == N.REGELN
