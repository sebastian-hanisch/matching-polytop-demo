"""Jede Zahl der README: Tabellenzeilen aus mpt_tabellen.json nachgebaut, Handwerte nachgerechnet und die löserunabhängigen Werte (Wertlücken,
Facettenzahlen, ganzzahlige Duale, Dualzulässigkeit) auf Teilreihen oder ganz neu gerechnet. Zahlen nachgeladener Ungleichungen hängen an der Ecke
des Lösers; dort wird neu nur ein Band geprüft."""

from pathlib import Path
from statistics import median

import pytest

import mpt_aufzaehlen as AZ
import mpt_constants as C
import mpt_dual as D
import mpt_evaluation as E
import mpt_facetten as FA
import mpt_instanzen as I
import mpt_lp as LP
import mpt_messreihen as M
import mpt_nachladen as N
from mpt_rng import SplitMix64

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
FLACH = " ".join(README.split())
T = E.tabellen()


def steht(text):
    assert " ".join(text.split()) in FLACH, text


def de(wert, stellen=2):
    return E.zahl(wert, stellen)


def tsd(wert):
    return E.zahl_gruppiert(wert)


# --- Handbeispiele ----------------------------------------------------------------------------------------------------------------------------

def test_hantel():
    h = I.hantel()
    assert len(D.alle_matchings(h.kanten)) == 20 and D.bestes_gewicht(6, h.kanten, h.gewichte, False) == 5
    assert LP.loese(6, h.kanten, h.gewichte)[0] == pytest.approx(6)
    assert AZ.anzahl_ungerader_mengen(6) == 26 and len(FA.facettenmengen(6, h.kanten)) == 2 and len(FA.gradknoten(6, h.kanten)) == 2
    steht("20 Matchings, bestes Gewicht 5")
    steht("und hat den Wert 6 (Lücke 20 %). Von 26 ungeraden Mengen sind 2 Facetten (die Dreiecke), von 6 Gradschranken 2")


def test_fuenf_knoten():
    k = I.k5()
    x = [0.25] * 10
    assert sum(x) == 2.5
    dreiecke = [m for m in AZ.ungerade_masken(5)[0] if bin(m).count("1") == 3]
    assert len(dreiecke) == 10 and all(N.verletzung(k.kanten, x, AZ.menge_aus_maske(m)) < 0 for m in dreiecke)
    assert LP.loese(5, k.kanten, k.gewichte, [frozenset(range(5))])[0] == pytest.approx(2)
    assert len(FA.facettenmengen(5, k.kanten)) == 11
    steht("x = ¼ gibt 5/2 und erfüllt alle zehn Dreiecksungleichungen")
    steht("11 ungerade Mengen sind Facetten")


def test_hantel_padberg_rao_laedt_mehr_als_zwei_mengen():
    h = I.hantel()
    anzahlen = {r: N.lauf(6, h.kanten, h.gewichte, r).anzahl for r in (N.PR_ALLE, N.KOMP_ALLE)}
    assert anzahlen[N.KOMP_ALLE] == 2 and 2 <= anzahlen[N.PR_ALLE] <= 6          # in der Messung vier (löserabhängig)
    steht("in der Messung vier Mengen statt zwei")


# --- Häufigkeit -------------------------------------------------------------------------------------------------------------------------------

NAMEN = {
    "gnp15-0.4-eins": "G(15; 0,4), alle 1", "gnp15-0.4-90-110": "G(15; 0,4), 90 bis 110", "gnp15-0.4-1-100": "G(15; 0,4), 1 bis 100",
    "gnp14-0.4-eins": "G(14; 0,4), alle 1", "gnp14-0.4-90-110": "G(14; 0,4), 90 bis 110", "gnp14-0.4-1-100": "G(14; 0,4), 1 bis 100",
    "gnp15-0.15-90-110": "G(15; 0,15), 90 bis 110", "gnp15-0.25-90-110": "G(15; 0,25), 90 bis 110",
    "gnp15-0.7-90-110": "G(15; 0,7), 90 bis 110", "gnp15-1.0-90-110": "G(15; 1,0), 90 bis 110",
    "karte15-40-eins": "Karte 15, Reichweite 40, alle 1", "karte15-40-naehe": "Karte 15, Reichweite 40, Nähe",
    "karte21-30-naehe": "Karte 21, Reichweite 30, Nähe",
}


def test_tabelle_haeufigkeit():
    assert set(NAMEN) == set(T["haeufigkeit"])
    for key, z in T["haeufigkeit"].items():
        v = f"{z['v_schliesst']} von {z['v_geprueft']}" if z["n"] % 2 else "n gerade"
        steht(f"| {NAMEN[key]} | {z['mit_luecke']} | {de(z['luecke_median'])} % | {de(z['luecke_max'])} % | {v} |")
        assert z["instanzen"] == 300


def test_summen_der_haeufigkeit():
    h = T["haeufigkeit"].values()
    gesamt = sum(z["instanzen"] for z in h)
    assert gesamt == 3900 == sum(z["halbzahlig"] for z in h) == sum(z["pr_ganz_optimal"] for z in h)
    mit = sum(z["mit_luecke"] for z in h)
    assert mit == sum(z["komp_wert_mit_luecke"] for z in h)
    steht(f"In diesen {tsd(gesamt)} Graphen waren alle gelieferten Ecken des LP mit Gradschranken halbzahlig")
    steht(f"Padberg–Rao endete auf allen {tsd(gesamt)} ganzzahlig und optimal")
    steht(f"auf allen {tsd(mit)} Graphen mit Wertlücke")


@pytest.mark.parametrize("key", ["karte15-40-naehe", "gnp14-0.4-90-110"])
def test_wertluecken_einer_reihe_neu_gerechnet(key):
    """Wertlücke, Lückengrößen und „alle Knoten schließen die Lücke“ hängen nur an LP-Werten und Optima, nicht an der Ecke."""
    zeile = next(z for z in M.ZEILEN_HAEUFIGKEIT if z[0] == key)
    _, familie, n, param, w = zeile
    mit, prozente, v_ok = 0, [], 0
    for i in range(M.ANZAHL_HAEUFIGKEIT):
        g = M.instanz(familie, M.SEED_HAEUFIGKEIT + i, n, param, w)
        opt = M.optimum(g)
        wert = LP.loese(g.n, g.kanten, g.gewichte)[0]
        if M.hat_luecke(wert, opt):
            mit += 1
            prozente.append(M.luecke_prozent(wert, opt))
            if n % 2:
                v_ok += not M.hat_luecke(LP.loese(g.n, g.kanten, g.gewichte, [frozenset(range(n))])[0], opt)
    z = T["haeufigkeit"][key]
    assert mit == z["mit_luecke"] and v_ok == z["v_schliesst"]
    assert round(median(prozente), 2) == pytest.approx(z["luecke_median"], abs=0.011)
    assert round(max(prozente), 2) == pytest.approx(z["luecke_max"], abs=0.011)


def test_parittaetssaetze():
    h = T["haeufigkeit"]
    assert h["karte15-40-naehe"]["v_schliesst"] == 49 and h["karte15-40-naehe"]["v_geprueft"] == 219
    assert h["karte21-30-naehe"]["v_schliesst"] == 9 and h["karte21-30-naehe"]["v_geprueft"] == 232
    assert h["gnp15-0.15-90-110"]["v_schliesst"] == 19 and h["gnp15-0.15-90-110"]["v_geprueft"] == 64
    for key in ("gnp15-0.4-eins", "gnp15-0.4-90-110", "gnp15-0.7-90-110", "gnp15-1.0-90-110", "gnp15-0.25-90-110"):
        assert h[key]["v_schliesst"] > 0.8 * h[key]["v_geprueft"]                   # „meist“ in den dichten Reihen
    steht("(49 von 219 bzw. 9 von 232) und nicht in G(15; 0,15) (19 von 64)")


# --- Facetten ----------------------------------------------------------------------------------------------------------------------------------

def test_facettenpruefung_aller_kleinen_graphen():
    f = T["facettenregel"]
    assert (f["graphen"], f["pruefungen"], f["ungerade_mengen"], f["facettenmengen"], f["zufallsziele"]) == (1245, 84408, 63887, 10882, 12450)
    steht(f"an allen {tsd(f['graphen'])} Graphen mit 2 bis 7 Knoten und mindestens einer Kante: {tsd(f['pruefungen'])} Einzelprüfungen")
    steht(f"dazu {tsd(f['zufallsziele'])} Zufallsziele")
    steht(f"Von {tsd(f['ungerade_mengen'])} ungeraden Mengen erfüllen {tsd(f['facettenmengen'])} die Bedingung")


def test_tabelle_facettenanteil():
    namen = {"gnp15-0.25": "G(15; 0,25)", "gnp15-0.4": "G(15; 0,4)", "gnp15-0.7": "G(15; 0,7)", "karte15-40": "Karte 15, Reichweite 40"}
    for key, z in T["facettenanteil"].items():
        steht(f"| {namen[key]} | {de(z['anteil_prozent'], 1) if z['anteil_prozent'] % 1 else f'{z['anteil_prozent']:.1f}'.replace('.', ',')} % "
              f"| {z['v_ist_facette']} von {z['instanzen']} |")
    assert AZ.anzahl_ungerader_mengen(15) == 16369


@pytest.mark.parametrize("key", ["gnp15-0.25", "karte15-40"])
def test_facettenanteil_neu_gerechnet(key):
    _, familie, n, param, w = next(z for z in M.ZEILEN_FACETTEN if z[0] == key)
    messungen = [M.miss_facettenanteil(M.instanz(familie, M.SEED_FACETTEN + i, n, param, w)) for i in range(M.ANZAHL_FACETTEN)]
    neu = M.fasse_facettenanteil(messungen, n)
    z = T["facettenanteil"][key]
    assert neu == {k: z[k] for k in neu}


# --- Auswahlregeln ------------------------------------------------------------------------------------------------------------------------------

REGEL_ZEILEN = {"gnp15-0.4-eins": "G(15; 0,4), alle 1", "gnp15-0.4-90-110": "G(15; 0,4), 90 bis 110",
                "gnp15-0.4-1-100": "G(15; 0,4), 1 bis 100", "karte15-40-eins": "Karte 15, alle 1", "karte15-40-naehe": "Karte 15, Nähe"}


def _med_max(z, spalte, stand="bis_wert"):
    v = z["spalten"][spalte][stand]
    return f"{de(v['median'], 1)} ({v['max']})"


def test_tabelle_auswahlregeln():
    for key, name in REGEL_ZEILEN.items():
        z = T["regeln"][key]
        assert z["instanzen"] == 100 and all(z["spalten"][s]["wert_nie"] == 0 for s in z["spalten"])
        pr = f"{de(z['spalten'][N.PR_EINE]['bis_wert']['median'], 1)} / {de(z['spalten'][N.PR_ALLE]['bis_wert']['median'], 1)}"
        steht(f"| {name} ({z['mit_luecke']}) | {_med_max(z, N.KLEINSTE)} | {_med_max(z, N.ZUFALL)} | {_med_max(z, N.GROESSTE)} | {pr} "
              f"| {_med_max(z, N.KOMP_ALLE)} |")
    z = T["regeln"]["gnp15-0.4-eins"]
    m = {s: de(z["spalten"][s]["bis_wert"]["median"], 1) for s in (N.KLEINSTE, N.ZUFALL, N.GROESSTE)}
    steht(f"Dieselben {z['mit_luecke']} Graphen, im Median {m[N.KLEINSTE]}, {m[N.ZUFALL]} oder {m[N.GROESSTE]}.")
    karte = T["regeln"]["karte15-40-naehe"]["spalten"]
    werte = [karte[s]["bis_wert"]["median"] for s in (N.KLEINSTE, N.ZUFALL, N.GROESSTE)]
    assert werte == sorted(werte)                                                        # „größte“ lädt dort am meisten nach
    steht(f"(Median {', '.join(de(w, 1) for w in werte)})")


def test_zaehlstand_bis_nichts_mehr_verletzt_ist():
    abweichend = {(key, s) for key, z in T["regeln"].items() for s in N.REGELN
                  if z["spalten"][s]["bis_ende"]["median"] != z["spalten"][s]["bis_wert"]["median"]}
    assert abweichend == {("karte15-40-eins", N.ZUFALL)}
    zz = T["regeln"]["karte15-40-eins"]["spalten"][N.ZUFALL]
    steht(f"bei „Zufall“ {de(zz['bis_ende']['median'], 1)} statt {de(zz['bis_wert']['median'], 1)}")
    g = T["regeln"]["gnp15-0.4-eins"]["spalten"][N.GROESSTE]
    steht(f"in G(15; 0,4), alle 1: {g['bis_ende']['max']} statt {g['bis_wert']['max']}")


def test_nur_facettenmengen_und_nicht_facetten():
    for z in T["regeln"].values():
        assert z["spalten"]["kleinste_facetten"]["bis_wert"]["median"] == z["spalten"][N.KLEINSTE]["bis_wert"]["median"]
    s = T["regeln"]["gnp15-0.4-eins"]["spalten"]
    assert s[N.KLEINSTE]["keine_facettenmenge"] == 0
    steht(f"keine der {tsd(s[N.KLEINSTE]['gewaehlt'])} mit „kleinste“ gewählten Mengen eine Nicht-Facette")
    steht(f"„Zufall“ wählt dort {s[N.ZUFALL]['keine_facettenmenge']} von {tsd(s[N.ZUFALL]['gewaehlt'])} Mengen")


def test_ganzzahlige_enden():
    mit = sum(z["mit_luecke"] for z in T["regeln"].values())
    for regel in (N.PR_ALLE, N.PR_EINE, N.KLEINSTE, N.ZUFALL, N.GROESSTE):
        assert sum(z["spalten"][regel]["ganzzahlig"] for z in T["regeln"].values()) == mit == 421
    for regel in (N.KOMP_ALLE, N.KOMP_EINE):
        assert sum(z["spalten"][regel]["ganzzahlig"] for z in T["regeln"].values()) == 420
    steht("endeten auf allen 421 Graphen mit Wertlücke ganzzahlig; die Komponentenregel (alle bzw. eine je Runde) auf 420")


def test_regelreihe_stichprobe_neu_gerechnet_als_band():
    """Die ersten 25 Graphen der Reihe G(15; 0,4), alle 1: dasselbe Bild (kleinste viel, Zufall dazwischen, größte wenige)."""
    werte = {s: [] for s in (N.KLEINSTE, N.ZUFALL, N.GROESSTE)}
    for i in range(25):
        seed = M.SEED_REGELN + i
        g = I.gnp(seed, 15, 0.4, I.EINS)
        opt = M.optimum(g)
        if not M.hat_luecke(LP.loese(g.n, g.kanten, g.gewichte)[0], opt):
            continue
        for s in werte:
            m = M.miss_regel(g, seed, s, opt)
            werte[s].append(m["bis_wert"])
    meds = {s: median(v) for s, v in werte.items()}
    assert meds[N.GROESSTE] <= 2 and meds[N.KLEINSTE] >= 25 and meds[N.KLEINSTE] >= 3 * meds[N.ZUFALL] >= 3 * meds[N.GROESSTE]


# --- große Graphen ------------------------------------------------------------------------------------------------------------------------------

def test_tabelle_grosse_graphen():
    for key, z in T["gross"].items():
        n, w = z["n"], C.GEWICHTE_NAMEN[z["gewichte"]]
        pr, komp = z["pr"], z["komp"]
        steht(f"| G({n}; 4/{n - 1}), {w} | {z['mit_luecke']} | {de(pr['median'], 1)} / {pr['max']} | {de(komp['median'], 1)} / {komp['max']} "
              f"| {komp['erreicht_wert']} von {z['mit_luecke']} |")
        assert pr["ganz_optimal"] == pr["erreicht_wert"] == z["mit_luecke"] and z["instanzen"] == 100
    mit = sum(z["mit_luecke"] for z in T["gross"].values())
    verfehlt = mit - sum(z["komp"]["erreicht_wert"] for z in T["gross"].values())
    steht(f"Padberg–Rao endete auf allen {mit} Graphen mit Wertlücke ganzzahlig und optimal")
    steht(f"Die Komponentenregel verfehlte den Wert auf {verfehlt} dieser {mit}")
    steht(f"die größte Zahl bei Padberg–Rao ist {max(z['pr']['max'] for z in T['gross'].values())}")


def test_grosse_graphen_stichprobe():
    messungen = [M.miss_gross(I.gnp(M.SEED_GROSS + i, 40, 4 / 39, I.NAHE_BEIEINANDER)) for i in range(20)]
    z = M.fasse_gross(messungen)
    assert z["pr"]["erreicht_wert"] == z["pr"]["ganz_optimal"] == z["mit_luecke"] > 0
    assert z["pr"]["median"] <= 6 and z["komp"]["median"] >= z["pr"]["median"]


def test_grenzen_der_app():
    assert (C.AUFZAEHL_MAX_N, C.FACETTEN_MAX_N, C.HILFSGRAPH_MAX_N, C.N_MAX) == (15, 15, 12, 101)
    assert (C.GROSS_MAX_RUNDEN, C.GROSS_ZEITBUDGET, C.KOMP_AUTOMATISCH_BIS_KANTEN) == (150, 1.0, 600)
    steht("brechen über 15 Knoten nach 150 Runden oder 1 s ab")
    steht("bei mehr als 600 Kanten läuft die Komponentenregel in Experiment 5 erst auf Klick")
    b = C.BEISPIEL_HAENGT
    assert (b["n"], b["p"], b["gw"], b["seed"]) == (15, 25, I.WEIT, 139)
    steht("(n = 15, p = 25 %, Gewichte 1 bis 100, Zufalls-Seed 139)")


# --- duale Seite --------------------------------------------------------------------------------------------------------------------------------

def test_tdi_summen_und_tabelle():
    andere = [z for z in T["tdi"] if z["system"] != "schnitt"]
    versuche = sum(z["versuche"] for z in andere)
    assert all(z["ganzzahlig_gleich_gut"] == z["versuche"] and z["ohne_beweis"] == 0 for z in andere)
    steht(f"in allen {len(andere)} Reihen mit zusammen {tsd(versuche)} Versuchen")
    for graph in ("K4", "K6"):
        zellen = []
        for gew in ("eins", "0..3", "0..20"):
            z = E.tdi_zeile(graph, "schnitt", gew)
            zellen.append(f"{z['ganzzahlig_gleich_gut']} von {z['versuche']}")
        steht(f"| {graph} | {' | '.join(zellen)} |")
    z = E.tdi_zeile("G8", "mengen", "eins")
    steht(f"war es in {z['lp_dual_gebrochen']} von {z['versuche']} Versuchen gebrochen")


@pytest.mark.parametrize("graph, gew, lo, hi", [("K4", "0..3", 0, 3), ("K6", "0..3", 0, 3)])
def test_tdi_schnittform_neu_gerechnet(graph, gew, lo, hi):
    """Der beste ganzzahlige Dualwert ist eindeutig bestimmt, also löserunabhängig."""
    import mpt_make_tables as W

    gi = [name for name, _, _ in W.TDI_GRAPHEN].index(graph)
    wi = [name for name, _, _ in W.TDI_GEWICHTE].index(gew)
    n = int(graph[1])
    kanten = D.vollstaendiger_graph(n)
    zeilen = D.system_zeilen(n, kanten, "schnitt")
    ok = 0
    for t in range(200):
        w = D.ziehe_zielgewichte(SplitMix64(W.SEED_TDI_GEWICHT + 100000 * gi + 10000 * wi + t), len(kanten), lo, hi)
        wert, _ = D.duales(zeilen, w, True, zeitlimit=20)
        ok += abs(wert - D.bestes_gewicht(n, kanten, w, True)) < 1e-6
    assert ok == E.tdi_zeile(graph, "schnitt", gew)["ganzzahlig_gleich_gut"]


def test_bluetenpreise_zahlen_und_stichprobe():
    s = T["bluete"]["summe"]
    assert s["karten"] == 600 == s["optimales_dual"]
    steht(f"auf **{s['optimales_dual']} von {s['karten']}** Karten")
    steht(f"HiGHS liefert dieselben Mengenpreise nur auf {s['gleiche_preise_wie_loeser']} Karten. {s['karten_mit_mengenpreis']} Karten haben")
    steht(f"von zusammen {s['mengen_mit_preis']} solchen Mengen sind {s['keine_facettenmenge']} keine Facettenmengen")
    import mpt_make_tables as W

    for i in range(30):                       # Zulässigkeit und Wert sind exakt prüfbar
        assert W.miss_bluete(W.bluetenkarte(i)[0])["optimal"], i


def test_blueten_beispiel_der_app():
    b = E.pruefe_bluete()
    assert b.zulaessig and b.dualwert == b.primal and b.lp_wert == pytest.approx(b.primal)
    assert E.verdict_bluete(b)[0] == "success"
    bb = T["bluete"]["beispiel"]
    assert len(bb["z"]) >= 2 and 10 <= bb["n"] <= 12


def test_keine_planungswoerter_in_readme_und_app():
    app = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    import re

    for text in (README, app):
        for muster in (r"\bStück", r"\bLinie\b", r"\bPlan\b", r"Phase 0", r"Vormessung", r"\bV[1-9]\b", r"\bB[1-9]\b", r"\bZ[1-5]\b"):
            assert not re.search(muster, text), (muster, re.search(muster, text).group(0))
