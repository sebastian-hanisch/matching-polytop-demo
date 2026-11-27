"""Verdikte als reine Funktionen: jeder Zweig, jede Schwelle und jede Zahl im Text an handgesetzten Werten."""

import pytest

import mpt_evaluation as E
import mpt_nachladen as N


# --- Experiment 1 -----------------------------------------------------------------------------------------------------------------------------

def test_luecke_geschlossen_nennt_wert_optimum_luecke_und_anzahl():
    art, text = E.verdict_luecke(6.0, 5, False, 2, 1, "fertig", True)
    assert art == "success"
    assert "LP-Wert 6, Optimum 5" in text and "20,00 %" in text and "2 Ungleichungen in 1 Runde " in text and "ganzzahlig und optimal" in text


def test_luecke_einzahl_und_gebrochene_werte():
    _, text = E.verdict_luecke(2.5, 2, False, 1, 1, "fertig", True)
    assert "LP-Wert 2,5, Optimum 2" in text and "25,00 %" in text and "1 Ungleichung in 1 Runde" in text


def test_ohne_luecke_und_ganzzahlig():
    art, text = E.verdict_luecke(5.0 + 1e-6, 5, True, 0, 0, "fertig", True)          # innerhalb der Toleranz
    assert art == "success" and "Hier fehlt für dieses Ziel nichts" in text and "(5)" in text and "Ungleichung" not in text


def test_schwelle_der_wertluecke():
    assert E.verdict_luecke(5 + 2e-5, 5, False, 3, 2, "fertig", True)[1].startswith("LP-Wert")
    assert E.verdict_luecke(5 + 0.9e-5, 5, True, 0, 0, "fertig", True)[1].startswith("Hier fehlt")


def test_wert_stimmt_aber_gebrochen():
    art, text = E.verdict_luecke(5.0, 5, False, 3, 2, "fertig", True)
    assert art == "info" and "gebrochen" in text and "3 Ungleichungen in 2 Runden" in text and "mehrere beste LP-Lösungen" in text
    art, text = E.verdict_luecke(5.0, 5, False, 0, 0, "fertig", False)
    assert art == "info" and "nach, bis" not in text


def test_abgebrochen_und_unbestimmt():
    assert E.verdict_luecke(6.0, 5, False, 7, 7, "abgebrochen", False)[0] == "warning"
    assert E.verdict_luecke(6.0, 5, False, 7, 7, "fertig", False)[0] == "warning"
    art, text = E.verdict_luecke(6.0, None, False, 7, 7, "fertig", True)
    assert art == "warning" and "nicht bestimmt" in text


# --- Experiment 2 -----------------------------------------------------------------------------------------------------------------------------

def test_facetten_verdikt():
    assert E.verdict_facetten(2, 26) == ("info", "Von 26 ungeraden Mengen sind 2 Facetten.")
    assert E.verdict_facetten(1, 4)[1] == "Von 4 ungeraden Mengen ist genau eine eine Facette."
    art, text = E.verdict_facetten(0, 16369)
    assert art == "success" and "16.369" in text and "bipartit" in text
    assert E.verdict_facetten(0, 0)[0] == "info" and "keine ungerade Menge" in E.verdict_facetten(0, 0)[1]


# --- Experiment 3 -----------------------------------------------------------------------------------------------------------------------------

def _mediane(k, z, g):
    return {N.KLEINSTE: k, N.ZUFALL: z, N.GROESSTE: g}


def test_regeln_grosser_unterschied():
    art, text = E.verdict_regeln(_mediane(59, 10, 1), 99, "bis_wert", "G(15; 0,4), Gewichte alle 1")
    assert art == "warning" and "99 Graphen" in text and "59, 10 oder 1" in text and "bis der Wert stimmt" in text and "keine Aussage" in text


def test_regeln_kaum_unterschied():
    art, text = E.verdict_regeln(_mediane(1.5, 2, 2), 72, "bis_ende", "Karte")
    assert art == "info" and "1,5, 2 oder 2" in text and "wenig Unterschied" in text and "bis die Regel nichts mehr findet" in text


def test_regeln_schwelle_dreifach_inklusive():
    assert E.verdict_regeln(_mediane(6, 4, 2), 10, "bis_wert", "x")[0] == "warning"      # genau 3-fach
    assert E.verdict_regeln(_mediane(5.9, 4, 2), 10, "bis_wert", "x")[0] == "info"


def test_regel_auf_dem_graphen():
    assert E.verdict_regel_instanz("R", 7, "fertig", "bis_wert") == ("info", "Auf diesem Graphen (R): 7 Ungleichungen nachgeladen, bis der Wert stimmt.")
    assert "1 Ungleichung nachgeladen" in E.verdict_regel_instanz("R", 1, "fertig", "bis_ende")[1]
    assert E.verdict_regel_instanz("R", None, "abgebrochen", "bis_wert")[1].endswith("(Runden- oder Zeitgrenze erreicht).")
    assert E.verdict_regel_instanz("R", 5, "abgebrochen", "bis_ende")[0] == "warning"
    assert E.verdict_regel_instanz("R", 5, "abgebrochen", "bis_wert")[0] == "info"       # der Wert wurde vor dem Abbruch erreicht
    assert "nie" in E.verdict_regel_instanz("R", None, "fertig", "bis_wert")[1]
    art, text = E.verdict_regel_instanz("R", None, "fertig", "bis_wert", optimum_bekannt=False)
    assert art == "warning" and "Optimum ist nicht bestimmt" in text and "nie" not in text
    assert E.verdict_regel_instanz("R", 4, "fertig", "bis_ende", optimum_bekannt=False)[0] == "info"


def test_zaehle():
    lauf = N.Lauf(N.PR_ALLE, (N.Schritt((), 6.0, ()), N.Schritt((frozenset({0, 1, 2}),), 5.0, ()), N.Schritt((frozenset({3, 4, 5}),), 5.0, ())),
                  "fertig", 3)
    assert E.zaehle(lauf, 5, "bis_wert") == 1 and E.zaehle(lauf, 5, "bis_ende") == 2 and E.zaehle(lauf, 4, "bis_wert") is None
    assert E.zaehle(lauf, None, "bis_wert") is None
    ab = N.Lauf(N.PR_ALLE, lauf.schritte, "abgebrochen", 3)
    assert E.zaehle(ab, 5, "bis_ende") is None and E.zaehle(ab, 5, "bis_wert") == 1


# --- Experiment 4 -----------------------------------------------------------------------------------------------------------------------------

def _zeile(n=15, mit=100, geprueft=100, schliesst=100, instanzen=300):
    return {"n": n, "mit_luecke": mit, "v_geprueft": geprueft, "v_schliesst": schliesst, "instanzen": instanzen}


def test_paritaet_zweige_und_schwelle():
    art, text = E.verdict_paritaet(_zeile(schliesst=290, geprueft=290, mit=290), "Reihe")
    assert art == "info" and "290 von 290" in text
    art, text = E.verdict_paritaet(_zeile(schliesst=5, geprueft=243, mit=243), "Karte")
    assert art == "warning" and "nur in 5 von 243" in text and "meist nicht" in text
    assert E.verdict_paritaet(_zeile(schliesst=50, geprueft=100), "x")[0] == "info"          # genau die Hälfte
    assert E.verdict_paritaet(_zeile(schliesst=49, geprueft=100), "x")[0] == "warning"
    assert "gerade" in E.verdict_paritaet(_zeile(n=14, geprueft=0, schliesst=0, mit=33), "x")[1] and "33 von 300" in E.verdict_paritaet(
        _zeile(n=14, geprueft=0, schliesst=0, mit=33), "x")[1]
    assert "keine der 300" in E.verdict_paritaet(_zeile(mit=0, geprueft=0, schliesst=0), "x")[1]


def test_v_allein_zweige():
    assert E.verdict_v_allein(6.0, None, 5)[1].startswith("Auf diesem Graphen ist n gerade")
    assert "keine Wertlücke" in E.verdict_v_allein(5.0, 5.0, 5)[1]
    art, text = E.verdict_v_allein(2.5, 2.0, 2)
    assert art == "success" and "von 2,5 auf das Optimum 2" in text
    art, text = E.verdict_v_allein(7.5, 7.2, 7)
    assert art == "warning" and "7,5 sinkt auf 7,2" in text and "Optimum ist 7" in text
    assert E.verdict_v_allein(7.5, 7.2, None)[0] == "warning"
    text = E.verdict_v_allein(492.0, 492.0, 488)[1]                       # die Ungleichung ändert nichts: nicht „sinkt auf“
    assert "bleibt bei 492" in text and "sinkt" not in text


# --- Experiment 5 -----------------------------------------------------------------------------------------------------------------------------

def test_trennen_zweige():
    art, text = E.verdict_trennen(2, "fertig", 2, "fertig", 1, None, True)
    assert art == "info" and "reicht die einfache Regel" in text and "Komponentenregel 2 Ungleichungen, Padberg–Rao 2 Ungleichungen" in text
    assert "Komponentenregel 1 Ungleichung, Padberg–Rao 4 Ungleichungen" in E.verdict_trennen(4, "fertig", 1, "fertig", 1, None, True)[1]
    art, text = E.verdict_trennen(2, "fertig", 43, "fertig", 30, None, True)
    assert art == "info" and "Padberg–Rao 2 Ungleichungen, Komponentenregel 43" in text and "reicht" not in text
    art, text = E.verdict_trennen(3, "fertig", 5, "fertig", 3, 0.5, False)
    assert art == "warning" and "findet nichts mehr" in text and "um 0,5 verletzt" in text and "über dem Optimum" in text
    art, text = E.verdict_trennen(3, "fertig", 5, "fertig", 3, 0.25, True)
    assert art == "warning" and "über dem Optimum" not in text
    art, text = E.verdict_trennen(3, "fertig", 150, "abgebrochen", 150, None, False)
    assert art == "warning" and "nach 150 Runden" in text and "nicht bestimmt" in text
    assert E.verdict_trennen(3, "abgebrochen", 5, "fertig", 3, None, True)[0] == "warning"


# --- Experiment 6 -----------------------------------------------------------------------------------------------------------------------------

def _tdi(system, ok, versuche=200, ohne=0, gewichte="0..20", graph="K4"):
    return {"graph": graph, "system": system, "gewichte": gewichte, "versuche": versuche, "ganzzahlig_gleich_gut": ok, "ohne_beweis": ohne}


def test_tdi_verdikte():
    art, text = E.verdict_tdi(_tdi("schnitt", 200))
    assert art == "warning" and "in 200 Versuchen kein Fehlfall, obwohl das System nicht TDI ist" in text
    art, text = E.verdict_tdi(_tdi("schnitt", 192))
    assert art == "warning" and "in 8 von 200 Versuchen" in text
    art, text = E.verdict_tdi(_tdi("facetten", 200))
    assert art == "info" and "Stichprobe" in text and "Cunningham und Marsh" in text
    assert "1 Versuch gab" in E.verdict_tdi(_tdi("mengen", 1, versuche=1))[1]
    assert E.verdict_tdi(_tdi("mengen", 199))[0] == "error"
    assert E.verdict_tdi(_tdi("mengen", 199, ohne=1))[0] == "warning"


def test_tdi_einzelfall_verdikte():
    ganz = E.TdiEinzelfall(2, 2.0, False, 2.0)
    assert E.verdict_tdi_einzelfall(ganz, "mengen")[0] == "success"
    schlecht = E.TdiEinzelfall(2, 2.0, False, 3.0)
    art, text = E.verdict_tdi_einzelfall(schlecht, "schnitt")
    assert art == "warning" and "Bestes Matching 2" in text and "Wert 3" in text and "Schnittform" in text
    assert E.verdict_tdi_einzelfall(E.TdiEinzelfall(2, None, None, None), "mengen")[0] == "warning"


def test_bluete_verdikte():
    gut = E.Bluetenbefund(True, 10.0, 10.0, 10.0, False)
    art, text = E.verdict_bluete(gut)
    assert art == "success" and "Wert 10" in text and "nicht eindeutig" in text
    assert "dieselben" in E.verdict_bluete(E.Bluetenbefund(True, 10.0, 10.0, 10.0, True))[1]
    assert E.verdict_bluete(E.Bluetenbefund(False, 10.0, 10.0, 10.0, False))[0] == "error"
    assert E.verdict_bluete(E.Bluetenbefund(True, 11.0, 10.0, 10.0, False))[0] == "error"
    assert E.verdict_bluete(E.Bluetenbefund(True, 10.0, 10.0, 11.0, False))[0] == "error"
    assert E.verdict_bluete(E.Bluetenbefund(True, 10.0, 10.0, None, False))[0] == "warning"


# --- Schreibweisen ----------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("wert, text", [(5.0, "5"), (4.999999999999, "5"), (2.5, "2,5"), (1.2345, "1,23"), (None, "–")])
def test_zahl(wert, text):
    assert E.zahl(wert) == text


@pytest.mark.parametrize("wert, text", [(0.5, "½"), (1 / 3, "⅓"), (2 / 3, "⅔"), (0.25, "¼"), (0.75, "¾"), (1.0, "1"), (0.2, "1/5"), (0.1234567, "0,12")])
def test_bruch(wert, text):
    assert E.bruch(wert) == text


def test_gruppierung_und_prozent():
    assert E.zahl_gruppiert(16369) == "16.369" and E.prozent(7.14, 2) == "7,14 %"
