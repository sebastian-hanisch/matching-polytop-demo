"""Messreihen: je Instanz eine Messung (reine Funktionen) und die Zusammenfassung zu Zeilen.

tools/mpt_make_tables.py rechnet damit mpt_tabellen.json; die Tests rechnen Stichproben derselben Funktionen nach. Seeds: je Messreihe ein eigener
Bereich ab SEED_BASIS, Instanz i hat den Zufalls-Seed Basis + i (kein gemeinsamer Strom über Instanzen)."""

from statistics import median

import mpt_facetten as FA
import mpt_instanzen as I
import mpt_lp as LP
import mpt_nachladen as N
import mpt_referenz as R
from mpt_rng import SplitMix64

SEED_HAEUFIGKEIT = 410000
SEED_REGELN = 420000
SEED_GROSS = 430000
SEED_FACETTEN = 440000
SEED_ZUFALLSWAHL = 425000       # eigener Strom der Zufallswahl: SEED_ZUFALLSWAHL + Instanzseed

# (Schlüssel, Familie, n, p bzw. Reichweite, Gewichtsart)
ZEILEN_HAEUFIGKEIT = (
    [(f"gnp15-0.4-{w}", "gnp", 15, 0.4, w) for w in I.GEWICHTE_GNP]
    + [(f"gnp14-0.4-{w}", "gnp", 14, 0.4, w) for w in I.GEWICHTE_GNP]
    + [(f"gnp15-{p}-90-110", "gnp", 15, p, I.NAHE_BEIEINANDER) for p in (0.15, 0.25, 0.7, 1.0)]
    + [("karte15-40-eins", "karte", 15, 40, I.EINS), ("karte15-40-naehe", "karte", 15, 40, I.NAEHE),
       ("karte21-30-naehe", "karte", 21, 30, I.NAEHE)]
)
ZEILEN_REGELN = (
    [(f"gnp15-0.4-{w}", "gnp", 15, 0.4, w) for w in I.GEWICHTE_GNP]
    + [("karte15-40-eins", "karte", 15, 40, I.EINS), ("karte15-40-naehe", "karte", 15, 40, I.NAEHE)]
)
ZEILEN_GROSS = [(f"gnp{n}-{w}", "gnp", n, 4 / (n - 1), w) for w in (I.NAHE_BEIEINANDER, I.WEIT) for n in (40, 41, 80, 81)]
ZEILEN_FACETTEN = (
    [(f"gnp15-{p}", "gnp", 15, p, I.EINS) for p in (0.25, 0.4, 0.7)] + [("karte15-40", "karte", 15, 40, I.EINS)]
)

ANZAHL_HAEUFIGKEIT = 300
ANZAHL_REGELN = 100
ANZAHL_GROSS = 100
ANZAHL_FACETTEN = 60

# Spalten der Regelmessung (Schlüssel im JSON): die sieben Regeln der App und dazu „kleinste“ nur unter den Facettenmengen
KLEINSTE_FACETTEN = "kleinste_facetten"
SPALTEN_REGELN = N.REGELN + (KLEINSTE_FACETTEN,)


def instanz(familie: str, seed: int, n: int, param, gewichtsart: str) -> I.Graph:
    if familie == "gnp":
        return I.gnp(seed, n, param, gewichtsart)
    if familie == "karte":
        return I.karte(seed, n, param, gewichtsart)
    raise ValueError(familie)


def optimum(g: I.Graph) -> int:
    wert, _ = R.optimum_milp(g.n, g.kanten, g.gewichte, zeitlimit=60)
    if wert is None:
        raise RuntimeError("Optimum nicht bestimmt")
    return wert


def hat_luecke(lp_wert: float, opt: int) -> bool:
    return lp_wert > opt + N.WERT_TOL


def luecke_prozent(lp_wert: float, opt: int) -> float:
    """Lücke in Prozent des Optimums: (LP-Wert - Optimum) / Optimum."""
    return 0.0 if opt <= 0 else 100.0 * (lp_wert - opt) / opt


def miss_haeufigkeit(g: I.Graph) -> dict:
    """Nur Gradschranken; dazu: schließt die eine Menge aller Knoten (bei ungeradem n) die Wertlücke; enden Padberg–Rao und Komponentenregel
    (alle je Runde) mit richtigem Wert und ganzzahlig."""
    opt = optimum(g)
    wert, x = LP.loese(g.n, g.kanten, g.gewichte)
    luecke = hat_luecke(wert, opt)
    v_schliesst = None
    if g.n % 2 == 1 and luecke:
        v_wert, _ = LP.loese(g.n, g.kanten, g.gewichte, [frozenset(range(g.n))])
        v_schliesst = not hat_luecke(v_wert, opt)
    pr = N.lauf(g.n, g.kanten, g.gewichte, N.PR_ALLE)
    komp = N.lauf(g.n, g.kanten, g.gewichte, N.KOMP_ALLE)
    return {
        "luecke": luecke,
        "prozent": luecke_prozent(wert, opt) if luecke else 0.0,
        "halbzahlig": LP.ist_halbzahlig(x),
        "v_schliesst": v_schliesst,
        "pr_ganz_optimal": pr.status == "fertig" and LP.ist_ganzzahlig(pr.x) and abs(pr.wert - opt) <= N.WERT_TOL,
        "komp_wert": komp.status == "fertig" and not hat_luecke(komp.wert, opt),
    }


def fasse_haeufigkeit(messungen: list) -> dict:
    mit = [m for m in messungen if m["luecke"]]
    prozente = sorted(m["prozent"] for m in mit)
    v = [m["v_schliesst"] for m in mit if m["v_schliesst"] is not None]
    return {
        "instanzen": len(messungen),
        "mit_luecke": len(mit),
        "luecke_median": round(median(prozente), 2) if prozente else None,
        "luecke_max": round(prozente[-1], 2) if prozente else None,
        "v_geprueft": len(v),
        "v_schliesst": sum(v),
        "halbzahlig": sum(m["halbzahlig"] for m in messungen),
        "pr_ganz_optimal": sum(m["pr_ganz_optimal"] for m in messungen),
        "komp_wert_mit_luecke": sum(m["komp_wert"] for m in mit),
    }


def miss_regel(g: I.Graph, seed: int, spalte: str, opt: int, facetten=None) -> dict:
    """Ein Lauf einer Auswahlregel: Ungleichungen und Runden bis zum richtigen Wert und bis die Regel nichts mehr findet."""
    aufzaehler = None
    regel = spalte
    if spalte == KLEINSTE_FACETTEN:
        regel = N.KLEINSTE
        aufzaehler = N.Aufzaehler(g.n, g.kanten, nur_masken=facetten)
    lauf = N.lauf(g.n, g.kanten, g.gewichte, regel, rng=SplitMix64(SEED_ZUFALLSWAHL + seed), aufzaehler=aufzaehler)
    if lauf.status != "fertig":
        raise RuntimeError("Lauf abgebrochen")
    bis = lauf.bis_zum_wert(opt)
    return {"bis_wert": None if bis is None else bis[1], "bis_ende": lauf.anzahl, "runden_ende": lauf.runden,
            "ganzzahlig": LP.ist_ganzzahlig(lauf.x), "lauf": lauf}


def fasse_zahlen(werte: list) -> dict:
    s = sorted(werte)
    return {"median": median(s) if s else None, "max": s[-1] if s else None, "werte": s}


def miss_gross(g: I.Graph) -> dict:
    """Padberg–Rao und Komponentenregel (beide alle je Runde) an dünnen großen Graphen."""
    opt = optimum(g)
    wert, _ = LP.loese(g.n, g.kanten, g.gewichte)
    if not hat_luecke(wert, opt):
        return {"luecke": False}
    aus = {"luecke": True}
    for name, regel in (("pr", N.PR_ALLE), ("komp", N.KOMP_ALLE)):
        lauf = N.lauf(g.n, g.kanten, g.gewichte, regel)
        if lauf.status != "fertig":
            raise RuntimeError("Lauf abgebrochen")
        aus[name] = lauf.anzahl
        aus[name + "_wert"] = not hat_luecke(lauf.wert, opt)
        aus[name + "_ganz_optimal"] = LP.ist_ganzzahlig(lauf.x) and abs(lauf.wert - opt) <= N.WERT_TOL
    return aus


def fasse_gross(messungen: list) -> dict:
    mit = [m for m in messungen if m["luecke"]]
    aus = {"instanzen": len(messungen), "mit_luecke": len(mit)}
    for name in ("pr", "komp"):
        zahlen = sorted(m[name] for m in mit)
        aus[name] = {"median": median(zahlen) if zahlen else None, "max": zahlen[-1] if zahlen else None,
                     "erreicht_wert": sum(m[name + "_wert"] for m in mit),
                     "ganz_optimal": sum(m[name + "_ganz_optimal"] for m in mit)}
    return aus


def miss_facettenanteil(g: I.Graph) -> dict:
    mengen = FA.facettenmengen(g.n, g.kanten)
    voll = (1 << g.n) - 1
    return {"anzahl": len(mengen), "v_ist_facette": voll in mengen}


def fasse_facettenanteil(messungen: list, n: int) -> dict:
    gesamt = 2 ** (n - 1) - n
    mittel = sum(m["anzahl"] for m in messungen) / len(messungen)
    return {"instanzen": len(messungen), "ungerade_mengen": gesamt, "anteil_prozent": round(100 * mittel / gesamt, 1),
            "v_ist_facette": sum(m["v_ist_facette"] for m in messungen)}
