"""Das gemeinsame Trennverfahren (mpt_trennung.py): je Einheit eine Mini-Instanz, von Hand gerechnet."""

import itertools

import pytest

import mpt_trennung as T


def test_zusammenziehen_vereinigt_kanten_ab_der_grenze_und_addiert_parallele():
    # Dreieck 0-1-2 mit Kapazität 1 auf 0-1: 0 und 1 werden eins; die zwei Kanten nach 2 werden zu einer mit 0,3 + 0,4.
    anzahl, kap, gruppen = T.zusammenziehen(3, [(0, 1, 1.0), (1, 2, 0.3), (0, 2, 0.4)])
    assert anzahl == 2 and gruppen == [[0, 1], [2]] and kap == pytest.approx({(0, 1): 0.7})
    # Schwelle 2: dieselbe Kante bleibt
    anzahl, kap, _ = T.zusammenziehen(3, [(0, 1, 1.0), (1, 2, 0.3), (0, 2, 0.4)], grenze=2.0)
    assert anzahl == 3 and kap == pytest.approx({(0, 1): 1.0, (1, 2): 0.3, (0, 2): 0.4})


def test_zusammenziehen_laesst_nullkanten_weg():
    anzahl, kap, gruppen = T.zusammenziehen(3, [(0, 1, 0.0), (1, 2, 1e-12)])
    assert anzahl == 3 and kap == {} and gruppen == [[0], [1], [2]]


def test_flussmatrix_ist_symmetrisch_ganzzahlig_und_gekappt():
    m = T.flussmatrix(2, {(0, 1): 7.5}).toarray()
    assert m[0, 1] == m[1, 0] == 2 * T.SKALA
    assert T.flussmatrix(2, {(0, 1): 0.25}).toarray()[0, 1] == T.SKALA // 4


def test_min_schnitt_auf_einem_weg():
    # Weg 0 - 1 - 2 mit 0,8 und 0,3: kleinster Schnitt zwischen 0 und 2 ist 0,3, die Seite von 0 ist {0, 1}
    m = T.flussmatrix(3, {(0, 1): 0.8, (1, 2): 0.3})
    wert, seite = T.min_schnitt(m, 0, 2)
    assert wert == 3 * T.SKALA // 10 and seite.tolist() == [True, True, False]


def test_gomory_hu_auf_dem_weg_hat_dieselben_zwei_werte():
    eltern, gewichte, fluesse = T.gomory_hu(3, {(0, 1): 0.8, (1, 2): 0.3})
    assert fluesse == 2 and eltern[0] == -1
    assert sorted(gewichte[1:]) == pytest.approx([0.3, 0.8])


def test_gomory_hu_leerer_und_unzusammenhaengender_graph():
    assert T.gomory_hu(0, {}) == ([], [], 0)
    eltern, gewichte, fluesse = T.gomory_hu(4, {(0, 1): 0.5})
    assert fluesse == 3 and sorted(gewichte[1:]) == pytest.approx([0.0, 0.0, 0.5])


def test_teilbaeume():
    # Wurzel 0, 1 unter 0, 2 und 3 unter 1
    assert T.teilbaeume([-1, 0, 1, 1]) == {1: frozenset({1, 2, 3}), 2: frozenset({2}), 3: frozenset({3})}


def test_schnittwert():
    assert T.schnittwert({(0, 1): 0.5, (1, 2): 0.25}, {1}) == pytest.approx(0.75)
    assert T.schnittwert({(0, 1): 0.5}, set()) == 0


def test_hantel_hilfsgraph_hat_einen_dreiecksschnitt_mit_wert_null(halb):
    # an der halben Lösung ist jeder Knoten satt: die Kanten zu z haben Kapazität 0, also schneidet ein Dreieck nichts durch
    kanten = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
    caps = [(u, v, 0.5) for u, v in kanten] + [(v, 6, 0.0) for v in range(6)]
    treffer = T.ungerade_schnitte(7, caps, [1] * 6 + [0])
    assert treffer and treffer[0][0] == pytest.approx(0.0)
    assert treffer[0][1] in ({0, 1, 2}, {3, 4, 5}, {0, 1, 2, 6}, {3, 4, 5, 6})


def test_schwelle_zwei_findet_die_subtour():
    # zwei Dreiecke mit Wert 1 je Dreieckskante und keiner Verbindung: der Schnitt um ein Dreieck hat Wert 0 < 2
    caps = [(u, v, 1.0) for t in ((0, 1, 2), (3, 4, 5)) for u, v in itertools.combinations(t, 2)]
    schnitte = T.baumschnitte(6, caps, grenze=2.0)
    kleinste = min(schnitte, key=lambda s: s[0])
    assert kleinste[0] == pytest.approx(0.0) and kleinste[1] in ({0, 1, 2}, {3, 4, 5})
    # ein Kreis aller sechs Knoten mit Wert 1 erfüllt die Subtour-Ungleichungen: kein Baumschnitt unter 2
    kreis = [(i, (i + 1) % 6, 1.0) for i in range(6)]
    assert all(w >= 2 - 1e-9 for w, _ in T.baumschnitte(6, kreis, grenze=2.0))


def test_reihenfolge_und_filter():
    schnitte = [(0.5, frozenset({0, 1, 2})), (0.5, frozenset({3})), (0.2, frozenset({0, 3, 4})), (1.2, frozenset({1}))]
    treffer = T.filtere_ungerade(schnitte, [1] * 5)
    assert [s for _, s in treffer] == [{0, 3, 4}, {3}, {0, 1, 2}]      # erst Wert, dann Größe, dann Nummern; 1,2 liegt über der Schwelle
    assert T.filtere_ungerade([(0.5, frozenset({0, 1}))], [1] * 5) == []


def test_fehlerfaelle():
    with pytest.raises(ValueError):
        T.ungerade_schnitte(3, [], [1, 0, 0])               # ungerade viele markiert
    with pytest.raises(ValueError):
        T.baumschnitte(3, [], grenze=2.5)                    # über dem Deckel
    assert T.baumschnitte(1, []) == []
    assert T.ungerade_schnitte(2, [(0, 1, 1.0)], [1, 1]) == []     # alles zusammengezogen: kein Schnitt
