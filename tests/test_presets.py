"""Presets: vollständig, innerhalb der Grenzen, und jedes zeigt, was sein Hilfetext sagt (ein Preset ohne Wirkung meldet keine Wirkung).

Zahlen nachgeladener Ungleichungen hängen an der Ecke des Lösers; sie werden nur als Band geprüft."""

import pytest

import mpt_constants as C
import mpt_evaluation as E
import mpt_lp as LP
import mpt_nachladen as N
import mpt_presets as P


def _einstellungen(name):
    pr = C.PRESETS[name]
    return E.Settings(pr["familie"], pr["n"], pr["p"], pr["r"], pr["gw"], pr["kw"], pr["seed"]).bereinigt()


def test_jedes_preset_hat_hilfe_und_alle_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_werte_innerhalb_der_grenzen_und_auf_den_schritten():
    for preset in C.PRESETS.values():
        assert C.N_MIN <= preset["n"] <= C.N_MAX and C.P_MIN <= preset["p"] <= C.P_MAX and C.R_MIN <= preset["r"] <= C.R_MAX
        assert 0 <= preset["seed"] <= C.SEED_MAX and preset["p"] % C.P_STEP == 0 and preset["r"] % C.R_STEP == 0


def test_standard_ist_die_hantel():
    assert next(iter(C.PRESETS)) == "Hantel"
    assert {k: s.default for k, s in P.SETTING_SPECS.items()}["familie_select"] == "hantel"


def test_hantel():
    a = E.analyse(_einstellungen("Hantel"))
    assert a.grad_wert == pytest.approx(6) and a.optimum == 5 and a.luecke == pytest.approx(20)
    art, text = E.verdict_luecke(a.grad_wert, a.optimum, LP.ist_ganzzahlig(a.grad_x), a.lauf.anzahl, a.lauf.runden, a.lauf.status,
                                 LP.ist_ganzzahlig(a.lauf.x))
    assert art == "success" and "LP-Wert 6, Optimum 5" in text and 2 <= a.lauf.anzahl <= 6


def test_fuenf_knoten_brauchen_die_menge_aller_knoten():
    a = E.analyse(_einstellungen("Fünf Knoten, alle gleich"))
    assert a.grad_wert == pytest.approx(2.5) and a.optimum == 2
    # welche beste LP-Ecke zuerst kommt, hängt am Löser; ohne die Menge aller Knoten geht es aber nie (x = 1/4 erfüllt alle Dreiecke)
    assert frozenset(range(5)) in a.lauf.mengen and a.lauf.wert == pytest.approx(2)
    assert E.verdict_v_allein(a.grad_wert, E.v_allein(a.graph, a.optimum), a.optimum)[0] == "success"


def test_dichter_zufallsgraph_die_regel_entscheidet():
    a = E.analyse(_einstellungen("Dichter Zufallsgraph (15)"))
    assert a.grad_wert == pytest.approx(7.5) and a.optimum == 7
    zahlen = {r: E.regel_lauf(a.graph, r, 3).anzahl for r in (N.KLEINSTE, N.ZUFALL, N.GROESSTE)}
    assert zahlen[N.GROESSTE] <= 3 and zahlen[N.KLEINSTE] >= 20 and zahlen[N.KLEINSTE] > zahlen[N.ZUFALL] > zahlen[N.GROESSTE]


def test_karte_mit_naehe_alle_knoten_genuegen_nicht():
    a = E.analyse(_einstellungen("Karte mit Nähe (15)"))
    assert a.optimum == 156 and a.grad_wert == pytest.approx(169)
    v = E.v_allein(a.graph, a.optimum)
    assert v > a.optimum + 1 and E.verdict_v_allein(a.grad_wert, v, a.optimum)[0] == "warning"


def test_duenner_graph_padberg_rao_braucht_viel_weniger_als_die_komponentenregel():
    a = E.analyse(_einstellungen("Dünner Graph (81)"))
    assert a.graph.n == 81 and a.optimum == 3999 and a.grad_wert == pytest.approx(4025.5)
    komp = E.regel_lauf(a.graph, N.KOMP_ALLE, 7)
    assert komp.status == "fertig" and a.lauf.anzahl <= 8 and komp.anzahl >= 25
    art, text = E.verdict_trennen(a.lauf.anzahl, a.lauf.status, komp.anzahl, komp.status, komp.runden, None, True)
    assert art == "info" and "reicht die einfache Regel" not in text


def test_bipartit_meldet_keine_wirkung():
    a = E.analyse(_einstellungen("Bipartit: nichts fehlt"))
    assert LP.ist_ganzzahlig(a.grad_x) and a.grad_wert == pytest.approx(a.optimum) and a.lauf.anzahl == 0
    art, text = E.verdict_luecke(a.grad_wert, a.optimum, True, 0, 0, a.lauf.status, True)
    assert art == "success" and text.startswith("Hier fehlt für dieses Ziel nichts")
    assert E.facettenbild(a.graph).mengen == ()


def test_jedes_preset_ohne_pruefungsfehler():
    for name in C.PRESETS:
        a = E.analyse(_einstellungen(name))
        assert not a.fehler and a.optimum is not None, name


def test_setting_specs_decken_jeden_preset_schluessel():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    assert set(P.KEPT) == {k for v in P.SICHTBAR.values() for k in v}
