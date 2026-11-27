"""Kern je Einheit an Mini-Instanzen: Instanzen, LP, Aufzählen, Hilfsgraph und Regeln, Facettenregel, Referenz, Dual."""

import itertools

import numpy as np
import pytest

import mpt_aufzaehlen as AZ
import mpt_dual as D
import mpt_facetten as FA
import mpt_instanzen as I
import mpt_lp as LP
import mpt_nachladen as N
import mpt_referenz as R
from mpt_rng import SplitMix64


# --- Instanzen ------------------------------------------------------------------------------------------------------------------------------

def test_generator_hat_feste_folge():
    rng = SplitMix64(0)
    assert [rng.next_u64() for _ in range(3)] == [16294208416658607535, 7960286522194355700, 487617019471545679]


def test_feste_graphen(hantel, k5):
    assert (hantel.n, hantel.m, hantel.gewichte) == (6, 7, (2, 2, 2, 1, 2, 2, 2))
    assert (k5.n, k5.m, set(k5.gewichte)) == (5, 10, {1})
    b = I.bipartit()
    assert all((u < 5) != (v < 5) for u, v in b.kanten) and len(set(b.kanten)) == b.m


@pytest.mark.parametrize("art", I.GEWICHTE_GNP)
def test_gnp_ist_deterministisch_und_gewichte_im_bereich(art):
    a, b = I.gnp(5, 12, 0.4, art), I.gnp(5, 12, 0.4, art)
    assert a == b and a.m >= 2
    lo, hi = {I.EINS: (1, 1), I.NAHE_BEIEINANDER: (90, 110), I.WEIT: (1, 100)}[art]
    assert all(lo <= w <= hi for w in a.gewichte)
    assert list(a.kanten) == sorted(a.kanten)


def test_gnp_zieht_bei_zu_wenig_kanten_neu():
    g = I.gnp(1, 5, 0.05, I.EINS)
    assert g.m >= 2


def test_karte_kanten_und_gewicht_naehe():
    g = I.karte(11, 15, 40, I.NAEHE)
    for (u, v), w in zip(g.kanten, g.gewichte):
        d2 = (g.lage[u][0] - g.lage[v][0]) ** 2 + (g.lage[u][1] - g.lage[v][1]) ** 2
        assert d2 <= 40 * 40
        assert w == 1 + 40 - int(np.ceil(np.sqrt(d2) - 1e-12)) and w >= 1
    fehlend = set(itertools.combinations(range(15), 2)) - set(g.kanten)
    assert all((g.lage[u][0] - g.lage[v][0]) ** 2 + (g.lage[u][1] - g.lage[v][1]) ** 2 > 1600 for u, v in fehlend)


def test_naehe_gewicht_von_hand():
    assert I.naehe_gewicht(40, 25) == 36       # Abstand 5
    assert I.naehe_gewicht(40, 26) == 35       # Abstand 5,1 wird auf 6 aufgerundet
    assert I.naehe_gewicht(40, 1600) == 1


def test_ungueltige_eingaben():
    for aufruf in (lambda: I.gnp(1, 2, 0.5, I.EINS), lambda: I.gnp(1, 5, 0.0, I.EINS), lambda: I.karte(1, 5, 0, I.EINS),
                   lambda: I.karte(1, 5, 30, I.WEIT), lambda: I.ziehe_gewichte(SplitMix64(1), 2, "x")):
        with pytest.raises(ValueError):
            aufruf()


# --- LP --------------------------------------------------------------------------------------------------------------------------------------

def test_lp_auf_der_hantel_von_sechs_auf_fuenf(hantel):
    wert, x = LP.loese(6, hantel.kanten, hantel.gewichte)
    assert wert == pytest.approx(6.0) and LP.ist_halbzahlig(x) and not LP.ist_ganzzahlig(x)
    wert1, _ = LP.loese(6, hantel.kanten, hantel.gewichte, [{0, 1, 2}])
    assert wert1 == pytest.approx(5.0)
    wert2, x2 = LP.loese(6, hantel.kanten, hantel.gewichte, [{0, 1, 2}, {3, 4, 5}])
    assert wert2 == pytest.approx(5.0) and LP.ist_ganzzahlig(x2)


def test_zeilen_von_hand(hantel):
    zeilen, spalten = LP.grad_zeilen(6, hantel.kanten)
    matrix, rechts = LP.baue_matrix(6, hantel.kanten, [{0, 1, 2}])
    assert matrix.shape == (7, 7) and rechts.tolist() == [1] * 6 + [1]
    assert matrix.toarray()[2].tolist() == [0, 1, 1, 1, 0, 0, 0]        # Grad von c: ac, bc, cd
    assert LP.mengen_zeile(hantel.kanten, {0, 1, 2}) == ([0, 1, 2], 1)
    assert len(zeilen) == len(spalten) == 14
    with pytest.raises(ValueError):
        LP.mengen_zeile(hantel.kanten, {0, 1})


def test_ganzzahlig_und_halbzahlig():
    assert LP.ist_ganzzahlig([0, 1, 0.999999999]) and not LP.ist_ganzzahlig([0.5])
    assert LP.ist_halbzahlig([0.5, 1, 0]) and not LP.ist_halbzahlig([1 / 3])


def test_lp_ohne_kanten():
    wert, x = LP.loese(3, (), ())
    assert wert == 0.0 and len(x) == 0


# --- Aufzählen -------------------------------------------------------------------------------------------------------------------------------

def test_popzahlen_und_summen_gegen_direktes_zaehlen():
    assert AZ.popzahlen(4).tolist() == [bin(i).count("1") for i in range(16)]
    g = I.gnp(3, 7, 0.6, I.WEIT)
    x = [((j * 37) % 11) / 10 for j in range(g.m)]
    summe = AZ.summen_innen(7, g.kanten, x)
    for maske in range(1 << 7):
        s = AZ.menge_aus_maske(maske)
        assert summe[maske] == pytest.approx(sum(w for (u, v), w in zip(g.kanten, x) if u in s and v in s))
    assert AZ.maske_aus_menge({0, 3}) == 9
    with pytest.raises(ValueError):
        AZ.popzahlen(25)


@pytest.mark.parametrize("n", [3, 4, 6, 15])
def test_zahl_der_ungeraden_mengen(n):
    masken, groessen = AZ.ungerade_masken(n)
    assert len(masken) == AZ.anzahl_ungerader_mengen(n)
    assert all(groessen >= 3) and all(g % 2 == 1 for g in groessen)


def test_zahlen_von_hand():
    assert AZ.anzahl_ungerader_mengen(6) == 26 and AZ.anzahl_ungerader_mengen(15) == 16369


def test_k5_bei_einem_viertel_ist_nur_die_menge_aller_knoten_verletzt(k5):
    x = [0.25] * 10                       # jedes Dreieck hat 3/4 <= 1, alle fünf Knoten 10/4 = 2,5 > 2
    a = N.Aufzaehler(5, k5.kanten)
    v = AZ.verletzungen(5, k5.kanten, x, a.masken, a.groessen)
    assert max(v[a.groessen == 3]) == pytest.approx(-0.25) and v[a.groessen == 5].max() == pytest.approx(0.5)
    assert a.waehle(x, "kleinste") == frozenset(range(5))


def test_gleichstand_in_den_drei_wahlen():
    masken = np.array([7, 11, 31])
    groessen = np.array([3, 3, 5])
    v = np.array([0.5, 0.5, 0.5])
    assert AZ.staerkste_menge(masken, groessen, v, "kleinste") == {0, 1, 2}       # kleinste Bitmaske unter den kleinsten
    assert AZ.staerkste_menge(masken, groessen, v, "groesste") == {0, 1, 2, 3, 4}
    gesehen = {AZ.staerkste_menge(masken, groessen, v, "zufall", SplitMix64(s)) for s in range(20)}
    assert len(gesehen) == 3
    assert AZ.staerkste_menge(masken, groessen, np.array([0.0, -1, 1e-7]), "kleinste") is None
    assert AZ.staerkste_menge(masken[:0], groessen[:0], v[:0], "kleinste") is None
    with pytest.raises(ValueError):
        AZ.staerkste_menge(masken, groessen, v, "zufall")
    with pytest.raises(ValueError):
        AZ.staerkste_menge(masken, groessen, v, "irgendwas")


# --- Hilfsgraph, Padberg–Rao, Komponentenregel -----------------------------------------------------------------------------------------------

def test_hilfsgraph_hantel_von_hand(hantel, halb):
    anzahl, caps, markiert = N.hilfsgraph_matching(6, hantel.kanten, halb)
    assert anzahl == 7 and markiert == [1] * 6 + [0]
    zu_z = [c for u, v, c in caps if v == 6]
    assert len(zu_z) == 6 and max(zu_z) == pytest.approx(0.0)          # jeder Knoten ist satt
    assert len(caps) == 6 + 6                                            # der Verbinder mit x = 0 fehlt


def test_ungerades_n_markiert_z(k5):
    _, _, markiert = N.hilfsgraph_matching(5, k5.kanten, [0.25] * 10)
    assert markiert == [1] * 6


def test_identitaet_verletzung_gleich_halbe_luecke_zum_schnitt(k5):
    x = [0.25] * 10
    anzahl, caps, _ = N.hilfsgraph_matching(5, k5.kanten, x)
    for groesse in (1, 3, 5):
        for u in itertools.combinations(range(5), groesse):
            schnitt = sum(c for a, b, c in caps if (a in u) != (b in u))
            assert N.verletzung(k5.kanten, x, u) == pytest.approx((1 - schnitt) / 2)


def test_padberg_rao_auf_der_hantel_und_auf_k5(hantel, halb, k5):
    gefunden, geprueft = N.padberg_rao(6, hantel.kanten, halb)
    assert geprueft == 6 and gefunden[0][0] == pytest.approx(0.5) and gefunden[0][1] in ({0, 1, 2}, {3, 4, 5})
    gefunden5, _ = N.padberg_rao(5, k5.kanten, [0.25] * 10)
    assert [u for _, u in gefunden5] == [frozenset(range(5))] and gefunden5[0][0] == pytest.approx(0.5)


def test_komponentenregel_auf_der_hantel_und_dem_fuenferkreis(hantel, halb, k5):
    assert [u for _, u in N.komponentenregel(6, hantel.kanten, halb)] == [{0, 1, 2}, {3, 4, 5}]
    ring = [0.5 if (b - a) in (1, 4) else 0.0 for a, b in k5.kanten]
    assert [u for _, u in N.komponentenregel(5, k5.kanten, ring)] == [frozenset(range(5))]
    assert N.komponentenregel(5, k5.kanten, [0.0] * 10) == []


def test_komponentenregel_ist_nur_eine_heuristik(k5):
    # x = 1/4: die Komponente aller fünf Knoten ist verletzt; an einer geraden Komponente findet die Regel dagegen nichts
    kanten = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5), (3, 5)]
    x = [0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5]
    x[3] = 0.1
    assert N.komponentenregel(6, kanten, x) == []                    # eine Komponente mit sechs Knoten (gerade)
    assert N.noch_verletzt(6, kanten, x) is not None                 # Padberg–Rao findet die Dreiecke


# --- Läufe ------------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("regel", N.REGELN)
def test_jede_regel_endet_auf_der_hantel_bei_fuenf(regel, hantel):
    lauf = N.lauf(6, hantel.kanten, hantel.gewichte, regel, rng=SplitMix64(1))
    assert lauf.status == "fertig" and lauf.schritte[0].wert == pytest.approx(6) and lauf.wert == pytest.approx(5)
    assert lauf.bis_zum_wert(5)[0] >= 1 and lauf.bis_zum_wert(None) is None and lauf.bis_zum_wert(4) is None
    assert lauf.anzahl == len(lauf.mengen) == sum(len(s.neu) for s in lauf.schritte)
    assert LP.ist_ganzzahlig(lauf.x) and N.noch_verletzt(6, hantel.kanten, lauf.x) is None


def test_komponentenregel_alle_laedt_auf_der_hantel_genau_beide_dreiecke(hantel):
    lauf = N.lauf(6, hantel.kanten, hantel.gewichte, N.KOMP_ALLE)
    assert lauf.runden == 1 and set(lauf.mengen) == {frozenset({0, 1, 2}), frozenset({3, 4, 5})}


def test_k5_braucht_genau_die_menge_aller_knoten(k5):
    for regel in (N.PR_ALLE, N.PR_EINE, N.KOMP_ALLE, N.KLEINSTE, N.GROESSTE):
        lauf = N.lauf(5, k5.kanten, k5.gewichte, regel)
        assert frozenset(range(5)) in lauf.mengen and lauf.wert == pytest.approx(2), regel


def test_abbruch_an_der_rundengrenze(hantel):
    lauf = N.lauf(6, hantel.kanten, hantel.gewichte, N.PR_EINE, max_runden=0)
    assert lauf.status == "abgebrochen" and lauf.runden == 0 and lauf.anzahl == 0


def test_abbruch_am_zeitbudget():
    g = I.gnp(3, 15, 0.4, I.EINS)
    lauf = N.lauf(g.n, g.kanten, g.gewichte, N.KLEINSTE, zeitbudget=-1.0)
    assert lauf.status == "abgebrochen"


def test_unbekannte_regel():
    with pytest.raises(ValueError):
        N.trenne("x", 3, [(0, 1)], [1.0])


# --- Zweige: jede Regel weicht irgendwo von ihrer Nachbarin ab ----------------------------------------------------------------------------------

def _anzahlen(regel, seeds=range(1, 13)):
    werte = []
    for seed in seeds:
        g = I.gnp(seed, 15, 0.4, I.EINS)
        lauf = N.lauf(g.n, g.kanten, g.gewichte, regel, rng=SplitMix64(seed))
        werte.append((lauf.anzahl, lauf.runden))
    return werte


@pytest.mark.parametrize("paar", [(N.PR_ALLE, N.PR_EINE), (N.KOMP_ALLE, N.KOMP_EINE), (N.KLEINSTE, N.GROESSTE), (N.KLEINSTE, N.ZUFALL),
                                  (N.ZUFALL, N.GROESSTE), (N.PR_ALLE, N.KOMP_ALLE)])
def test_regeln_weichen_voneinander_ab(paar):
    assert _anzahlen(paar[0]) != _anzahlen(paar[1])


def test_komponentenregel_bleibt_auf_manchen_instanzen_haengen():
    """Zufallsgraphen mit Gewichten 1 bis 100, auf denen die Regel in der Messung stehen blieb. Welche Ecke der Löser liefert, hängt am System;
    deshalb genügt hier mindestens eine der vier Instanzen."""
    haengt = 0
    for n, p, seed in ((15, 0.25, 139), (31, 0.15, 192), (25, 0.15, 452), (13, 0.35, 137)):
        g = I.gnp(seed, n, p, I.WEIT)
        lauf = N.lauf(g.n, g.kanten, g.gewichte, N.KOMP_ALLE)
        rest = N.noch_verletzt(g.n, g.kanten, lauf.x)
        if rest is not None:
            haengt += 1
            assert rest[0] > 1e-6 and lauf.wert >= R.optimum_milp(g.n, g.kanten, g.gewichte)[0] - 1e-6
            pr = N.lauf(g.n, g.kanten, g.gewichte, N.PR_ALLE)
            assert N.noch_verletzt(g.n, g.kanten, pr.x) is None
    assert haengt >= 1


def test_nur_facettenmengen_ist_eine_echte_einschraenkung():
    g = I.gnp(3, 15, 0.25, I.EINS)
    facetten = set(FA.facettenmengen(g.n, g.kanten))
    a = N.Aufzaehler(g.n, g.kanten, nur_masken=facetten)
    assert set(int(m) for m in a.masken) == facetten and len(a.masken) < len(N.Aufzaehler(g.n, g.kanten).masken)


# --- Facettenregel ----------------------------------------------------------------------------------------------------------------------------

def test_facettenregel_hantel(hantel):
    assert [AZ.menge_aus_maske(m) for m in FA.facettenmengen(6, hantel.kanten)] == [{0, 1, 2}, {3, 4, 5}]
    assert FA.gradknoten(6, hantel.kanten) == [2, 3]


def test_facettenregel_k5_und_bipartit(k5):
    mengen = FA.facettenmengen(5, k5.kanten)
    assert len(mengen) == 11 and FA.gradknoten(5, k5.kanten) == list(range(5))       # 10 Dreiecke und die Menge aller fünf
    b = I.bipartit()
    assert FA.facettenmengen(b.n, b.kanten) == []


def test_tabelle_perfekter_matchings_von_hand():
    adj = FA.nachbarmasken(4, [(0, 1), (1, 2), (2, 3)])     # Weg 0-1-2-3
    has = FA.tabelle_perfekter_matchings(4, adj)
    assert has[0b0000] and has[0b0011] and has[0b1111] and not has[0b0101] and not has[0b0111]
    with pytest.raises(ValueError):
        FA.tabelle_perfekter_matchings(16, [0] * 16)


def test_zusammenhang_und_trennende_knoten():
    adj = FA.nachbarmasken(5, [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4)])   # zwei Dreiecke, die sich in Knoten 2 treffen
    voll = 0b11111
    assert FA.zusammenhaengend(voll, adj) and not FA.zusammenhaengend(0b01001, adj) and FA.zusammenhaengend(0, adj)
    assert FA.trennende_knoten(voll, adj) == [2] and not FA.ist_zweizusammenhaengend(voll, adj)
    has = FA.tabelle_perfekter_matchings(5, adj)
    assert FA.ist_faktorkritisch(voll, has) and FA.knoten_ohne_perfektes_matching(voll, has) == []
    assert not FA.ist_facettenmenge(voll, adj, has) and FA.ist_facettenmenge(0b00111, adj, has)


def test_gradknoten_regeln():
    assert FA.gradknoten(2, [(0, 1)]) == [0, 1]                         # Einzelkante
    assert FA.gradknoten(3, [(0, 1), (1, 2), (0, 2)]) == []             # Dreieck: Grad 2 mit Dreieck
    assert FA.gradknoten(3, [(0, 1), (1, 2)]) == [1]                    # Weg: nur die Mitte


# --- Referenz --------------------------------------------------------------------------------------------------------------------------------

def test_matching_pruefer(hantel):
    assert R.ist_matching(6, hantel.kanten, (0, 3, 6))
    assert not R.ist_matching(6, hantel.kanten, (0, 1))        # beide an a
    assert not R.ist_matching(6, hantel.kanten, (0, 0))
    assert not R.ist_matching(6, hantel.kanten, (7,))


def test_milp_und_zertifikat(hantel):
    wert, auswahl = R.optimum_milp(6, hantel.kanten, hantel.gewichte)
    assert wert == 5 and auswahl == (0, 3, 6)
    assert R.optimum_milp(3, (), ()) == (0, ())
    assert R.auswahl_aus_loesung(6, hantel.kanten, [1, 0, 0, 1, 0, 0, 1]) == (0, 3, 6)
    assert R.auswahl_aus_loesung(6, hantel.kanten, [0.5] * 7) is None
    assert R.auswahl_aus_loesung(6, hantel.kanten, [1, 1, 0, 0, 0, 0, 0]) is None


# --- Dual ------------------------------------------------------------------------------------------------------------------------------------

def test_alle_matchings_zaehlung(hantel, k5):
    assert len(D.alle_matchings(hantel.kanten)) == 20 and len(D.alle_matchings(k5.kanten)) == 26


def test_k4_schnittform_ist_nicht_tdi():
    kanten = D.vollstaendiger_graph(4)
    zeilen = D.system_zeilen(4, kanten, "schnitt")
    w = [1] * 6
    assert D.bestes_gewicht(4, kanten, w, True) == 2
    wert_lp, _ = D.duales(zeilen, w, False)
    wert_ganz, _ = D.duales(zeilen, w, True)
    assert wert_lp == pytest.approx(2) and wert_ganz == pytest.approx(3)
    for system in ("mengen", "facetten", "perfekt"):
        wert_ganz, _ = D.duales(D.system_zeilen(4, kanten, system), w, True)
        assert wert_ganz == pytest.approx(2), system


def test_zwei_zeilen_beispiel():
    (ohne_lp, ohne_ganz), (_, mit_ganz) = D.zwei_zeilen_beispiel()
    assert ohne_lp == (0.5, 0.5) and ohne_ganz is None and mit_ganz == (0.0, 0.0, 1.0)


def test_dual_fehlerfaelle():
    with pytest.raises(ValueError):
        D.system_zeilen(4, D.vollstaendiger_graph(4), "x")
    with pytest.raises(ValueError):
        D.system_zeilen(9, D.vollstaendiger_graph(9), "mengen")
    assert D.bestes_gewicht(3, D.vollstaendiger_graph(3), [1, 1, 1], True) is None


def test_zielgewichte_bereich():
    w = D.ziehe_zielgewichte(SplitMix64(3), 100, 0, 3)
    assert set(w) == {0, 1, 2, 3}


def test_dualpruefer_von_hand(hantel):
    # y = 1 an c, z = 2 je Dreieck: Wert 1 + 2 + 2 = 5, jede Kante gedeckt
    ok, wert = D.pruefe_dual(hantel.kanten, hantel.gewichte, 0, [0, 0, 1, 0, 0, 0], [({0, 1, 2}, 2), ({3, 4, 5}, 2)], 0)
    assert ok and wert == 5
    ok, _ = D.pruefe_dual(hantel.kanten, hantel.gewichte, 0, [0] * 6, [({0, 1, 2}, 2), ({3, 4, 5}, 2)], 0)
    assert not ok                         # cd ist nicht gedeckt


def test_dual_aus_bluetenpreisen_formel():
    knoten, mengen, paar = D.dual_aus_bluetenpreisen([4, 6, 10], [([0, 1, 2], 3)])
    assert knoten == (0.0, 1.0, 3.0) and paar == 4.0 and mengen == ((frozenset({0, 1, 2}), 3.0),)


def test_eine_je_runde_nimmt_bei_gleicher_verletzung_die_kleinere_menge():
    """G(15; 0,4), alle Gewichte 1, Zufalls-Seed 1, erste Ecke mit Gradschranken: die Menge aller 15 Knoten und {4, 5, 6, 12, 13} sind gleich stark
    (0,5) verletzt. Die Gleichstandsregel zählt die Knoten der Menge U selbst, nicht die der Baumschnitt-Seite (die den Zusatzknoten enthalten kann)."""
    g = I.gnp(1, 15, 0.4, I.EINS)
    _, x = LP.loese(g.n, g.kanten, g.gewichte)
    gefunden, _ = N.padberg_rao(g.n, g.kanten, x)
    staerkste = max(v for v, _ in gefunden)
    gleich_stark = [u for v, u in gefunden if v > staerkste - 1e-7]
    assert len(gleich_stark) >= 2
    [gewaehlt], _ = N.trenne(N.PR_EINE, g.n, g.kanten, x)
    assert gewaehlt == min(gleich_stark, key=lambda u: (len(u), sorted(u))) and len(gewaehlt) < g.n
