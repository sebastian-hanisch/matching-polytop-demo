"""Erzeugt mpt_tabellen.json (die vorgerechneten Messreihen der App und der README).

    python -X utf8 tools/mpt_make_tables.py                # alles neu rechnen und schreiben
    python -X utf8 tools/mpt_make_tables.py --check        # neu rechnen und mit der Datei vergleichen (Exit 1 bei Abweichung)
    python -X utf8 tools/mpt_make_tables.py --teil tdi     # nur einen Abschnitt neu rechnen (mit --check: nur ihn vergleichen)

Braucht numpy, scipy und networkx (requirements-dev.txt; networkx nur für die Liste aller kleinen Graphen). Zahlen nachgeladener Ungleichungen
und die Dualwerte des Lösers hängen an der Ecke, die HiGHS liefert; --check ist ein Vergleich auf demselben System."""

import argparse
import json
import sys
import time
from math import gcd, isqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

import mpt_bluete_quelle as BQ  # noqa: E402
import mpt_dual as D  # noqa: E402
import mpt_facetten as FA  # noqa: E402
import mpt_instanzen as I  # noqa: E402
import mpt_lp as LP  # noqa: E402
import mpt_messreihen as M  # noqa: E402
from mpt_rng import SplitMix64  # noqa: E402

ZIEL = ROOT / "mpt_tabellen.json"

SEED_TDI_GEWICHT = 450000
SEED_TDI_GRAPH = 460000
SEED_BLUETE = 470000
SEED_VOLLSTAENDIG = 480000
TDI_VERSUCHE = 200
BLUETE_KARTEN = 600
ZIELE_JE_GRAPH = 10


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --- Häufigkeit, Regeln, große Graphen, Facettenanteil ------------------------------------------------------------------------------------

def teil_haeufigkeit():
    aus = {}
    for key, familie, n, param, w in M.ZEILEN_HAEUFIGKEIT:
        messungen = [M.miss_haeufigkeit(M.instanz(familie, M.SEED_HAEUFIGKEIT + i, n, param, w)) for i in range(M.ANZAHL_HAEUFIGKEIT)]
        aus[key] = {"familie": familie, "n": n, "param": param, "gewichte": w, **M.fasse_haeufigkeit(messungen)}
        log("häufigkeit", key, aus[key]["mit_luecke"])
    return aus


def teil_regeln():
    aus = {}
    for key, familie, n, param, w in M.ZEILEN_REGELN:
        zahlen = {s: {"bis_wert": [], "bis_ende": [], "ganzzahlig": 0} for s in M.SPALTEN_REGELN}
        mit_luecke, instanzen = 0, M.ANZAHL_REGELN
        nicht_facette = {s: [0, 0] for s in M.SPALTEN_REGELN}     # [gewählte Mengen, davon keine Facettenmenge]
        for i in range(instanzen):
            seed = M.SEED_REGELN + i
            g = M.instanz(familie, seed, n, param, w)
            opt = M.optimum(g)
            wert, _ = LP.loese(g.n, g.kanten, g.gewichte)
            if not M.hat_luecke(wert, opt):
                continue
            mit_luecke += 1
            facetten = set(FA.facettenmengen(g.n, g.kanten))
            for spalte in M.SPALTEN_REGELN:
                m = M.miss_regel(g, seed, spalte, opt, facetten)
                zahlen[spalte]["bis_wert"].append(m["bis_wert"] if m["bis_wert"] is not None else -1)
                zahlen[spalte]["bis_ende"].append(m["bis_ende"])
                zahlen[spalte]["ganzzahlig"] += m["ganzzahlig"]
                gewaehlt = m["lauf"].mengen
                nicht_facette[spalte][0] += len(gewaehlt)
                nicht_facette[spalte][1] += sum(sum(1 << v for v in s) not in facetten for s in gewaehlt)
        spalten = {}
        for s in M.SPALTEN_REGELN:
            erreicht = [v for v in zahlen[s]["bis_wert"] if v >= 0]
            spalten[s] = {"bis_wert": M.fasse_zahlen(erreicht), "wert_nie": mit_luecke - len(erreicht),
                          "bis_ende": M.fasse_zahlen(zahlen[s]["bis_ende"]), "ganzzahlig": zahlen[s]["ganzzahlig"],
                          "gewaehlt": nicht_facette[s][0], "keine_facettenmenge": nicht_facette[s][1]}
        aus[key] = {"familie": familie, "n": n, "param": param, "gewichte": w, "instanzen": instanzen, "mit_luecke": mit_luecke,
                    "spalten": spalten}
        log("regeln", key, mit_luecke, {s: spalten[s]["bis_wert"]["median"] for s in M.SPALTEN_REGELN})
    return aus


def teil_gross():
    aus = {}
    for key, familie, n, param, w in M.ZEILEN_GROSS:
        messungen = [M.miss_gross(M.instanz(familie, M.SEED_GROSS + i, n, param, w)) for i in range(M.ANZAHL_GROSS)]
        aus[key] = {"familie": familie, "n": n, "gewichte": w, **M.fasse_gross(messungen)}
        log("groß", key, aus[key])
    return aus


def teil_facettenanteil():
    aus = {}
    for key, familie, n, param, w in M.ZEILEN_FACETTEN:
        messungen = [M.miss_facettenanteil(M.instanz(familie, M.SEED_FACETTEN + i, n, param, w)) for i in range(M.ANZAHL_FACETTEN)]
        aus[key] = {"familie": familie, "n": n, "param": param, **M.fasse_facettenanteil(messungen, n)}
        log("facettenanteil", key, aus[key])
    return aus


# --- Facettenregel an allen kleinen Graphen (exakt, ganze Zahlen) -----------------------------------------------------------------------------

def rang_ganzzahlig(zeilen, ziel: int) -> int:
    """Rang einer ganzzahligen Matrix durch Elimination ohne Brüche (mit Kürzen durch den ggT); bricht bei `ziel` ab."""
    basis = {}                      # Pivotspalte -> reduzierte Zeile
    rang = 0
    for zeile in zeilen:
        z = list(zeile)
        for spalte, b in basis.items():
            if z[spalte]:
                f, g_ = z[spalte], b[spalte]
                z = [g_ * a - f * c for a, c in zip(z, b)]
                t = gcd(*z)
                if t > 1:
                    z = [a // t for a in z]
        pivot = next((j for j, a in enumerate(z) if a), None)
        if pivot is not None:
            basis[pivot] = z
            rang += 1
            if rang >= ziel:
                break
    return rang


def ist_facette_exakt(punkte, a, b) -> bool:
    """a·x <= b ist Facette des volldimensionalen Polytops mit diesen Ecken: gültig, und die straffen Ecken spannen Dimension m - 1."""
    straff = []
    for p in punkte:
        v = sum(ai * pi for ai, pi in zip(a, p))
        assert v <= b, "Ungleichung ungültig"
        if v == b:
            straff.append(p)
    if not straff:
        return False
    m = len(a)
    if m == 1:
        return True
    erster = straff[0]
    return rang_ganzzahlig(([x - y for x, y in zip(p, erster)] for p in straff[1:]), m - 1) == m - 1


def pruefe_facettenregel(n: int, kanten, seed: int, ziele: int = ZIELE_JE_GRAPH) -> dict:
    """Ein Graph: jede Vorzeichen-, Grad- und Mengenzeile exakt auf Facette prüfen und mit der Regel vergleichen; dazu die Vollständigkeit des
    Regelsystems mit zufälligen Zielen (LP gleich bestem Matching aus der Aufzählung). Liefert Zählungen; bei Abweichung ein AssertionError."""
    from scipy.optimize import linprog

    m = len(kanten)
    punkte = [[1 if j in s else 0 for j in range(m)] for s in D.alle_matchings(kanten)]
    zaehlung = {"pruefungen": 0, "ungerade_mengen": 0, "facettenmengen": 0}
    for j in range(m):
        zeile = [-1 if k == j else 0 for k in range(m)]
        assert ist_facette_exakt(punkte, zeile, 0), (kanten, "x >= 0", j)
        zaehlung["pruefungen"] += 1
    knoten = set(FA.gradknoten(n, kanten))
    grad_zeilen = {}
    for v in range(n):
        zeile = tuple(1 if v in e else 0 for e in kanten)
        if not any(zeile):
            continue
        facette = ist_facette_exakt(punkte, zeile, 1)
        assert facette == (v in knoten), (kanten, "Grad", v, facette)
        grad_zeilen[zeile] = facette
        zaehlung["pruefungen"] += 1
    adj = FA.nachbarmasken(n, kanten)
    has = FA.tabelle_perfekter_matchings(n, adj)
    regel_mengen = []
    for maske in range(1 << n):
        if maske.bit_count() < 3 or maske.bit_count() % 2 == 0:
            continue
        zaehlung["ungerade_mengen"] += 1
        regel = FA.ist_facettenmenge(maske, adj, has)
        zeile = tuple(1 if (maske >> u & 1 and maske >> v & 1) else 0 for u, v in kanten)
        grenze = (maske.bit_count() - 1) // 2
        facette = any(zeile) and ist_facette_exakt(punkte, zeile, grenze)
        zaehlung["pruefungen"] += 1
        if regel:
            zaehlung["facettenmengen"] += 1
            regel_mengen.append((zeile, grenze))
            assert facette, (kanten, "Menge sollte Facette sein", maske)
        else:
            # keine Facette, oder dieselbe Ungleichung wie eine Gradschranke (die dann selbst Facette ist)
            assert not facette or (grenze == 1 and grad_zeilen.get(zeile)), (kanten, "unerwartete Facette", maske)
    zeilen = [(z, 1) for z, f in grad_zeilen.items() if f] + regel_mengen
    a = np.array([z for z, _ in zeilen], dtype=float)
    b = np.array([r for _, r in zeilen], dtype=float)
    rng = SplitMix64(seed)
    for _ in range(ziele):
        w = [rng.below(21) - 5 for _ in range(m)]
        res = linprog(-np.array(w, dtype=float), A_ub=a, b_ub=b, bounds=(0, None), method="highs-ds")
        beste = max(sum(wi * pi for wi, pi in zip(w, p)) for p in punkte)
        assert res.status == 0 and abs(-res.fun - beste) < 1e-6, (kanten, w, res.fun, beste)
    return zaehlung


def alle_kleinen_graphen(hoechstens: int):
    """Alle Graphen mit 2 bis `hoechstens` (<= 7) Knoten und mindestens einer Kante, bis auf Isomorphie (Liste aus networkx)."""
    import networkx as nx

    for g in nx.graph_atlas_g():
        n = g.number_of_nodes()
        if 2 <= n <= hoechstens and g.number_of_edges():
            yield n, tuple(sorted(tuple(sorted(e)) for e in g.edges()))


def teil_facettenregel():
    summe = {"graphen": 0, "pruefungen": 0, "ungerade_mengen": 0, "facettenmengen": 0, "zufallsziele": 0, "bis_knoten": 7}
    for i, (n, kanten) in enumerate(alle_kleinen_graphen(7)):
        z = pruefe_facettenregel(n, kanten, SEED_VOLLSTAENDIG + i)
        summe["graphen"] += 1
        summe["zufallsziele"] += ZIELE_JE_GRAPH
        for k, v in z.items():
            summe[k] += v
    log("facettenregel", summe)
    return summe


# --- TDI --------------------------------------------------------------------------------------------------------------------------------------

TDI_GRAPHEN = (("K4", 4, True), ("K5", 5, True), ("K6", 6, True), ("K7", 7, True), ("G7", 7, False), ("G8", 8, False))
TDI_GEWICHTE = (("eins", 1, 1), ("0..3", 0, 3), ("0..20", 0, 20))


def teil_tdi():
    aus = []
    for gi, (name, n, fest) in enumerate(TDI_GRAPHEN):
        for form in D.SYSTEME:
            if form in ("perfekt", "schnitt") and (n % 2 or not fest):
                continue
            for wi, (wname, lo, hi) in enumerate(TDI_GEWICHTE):
                versuche = 1 if (wname == "eins" and fest) else TDI_VERSUCHE
                ganz_ok = lp_gebrochen = unbewiesen = 0
                for t in range(versuche):
                    rng = SplitMix64(SEED_TDI_GEWICHT + 100000 * gi + 10000 * wi + t)
                    kanten = D.vollstaendiger_graph(n) if fest else I.gnp(SEED_TDI_GRAPH + 1000 * n + t, n, 0.5, "eins").kanten
                    w = D.ziehe_zielgewichte(rng, len(kanten), lo, hi)
                    zeilen = D.system_zeilen(n, kanten, form)
                    bestes = D.bestes_gewicht(n, kanten, w, form in ("perfekt", "schnitt"))
                    wert_lp, y_lp = D.duales(zeilen, w, False)
                    assert wert_lp is not None and abs(wert_lp - bestes) < 1e-6, ("System beschreibt die Hülle nicht", name, form, w)
                    wert_ganz, _ = D.duales(zeilen, w, True, zeitlimit=20)
                    if wert_ganz is None:
                        unbewiesen += 1
                    else:
                        ganz_ok += abs(wert_ganz - bestes) < 1e-6
                    lp_gebrochen += bool(np.any(np.abs(y_lp - np.round(y_lp)) > 1e-6))
                aus.append({"graph": name, "n": n, "system": form, "gewichte": wname, "versuche": versuche, "ganzzahlig_gleich_gut": ganz_ok,
                            "ohne_beweis": unbewiesen, "lp_dual_gebrochen": lp_gebrochen})
                log("tdi", aus[-1])
    return aus


# --- Blütenpreise ------------------------------------------------------------------------------------------------------------------------------

class _Karte:
    """Eingabeform des kopierten Verfahrens: n, Nachbarlisten und Kostenmatrix (Fahrzeit = aufgerundeter Abstand)."""

    def __init__(self, g):
        self.n = g.n
        adj = [[] for _ in range(g.n)]
        kosten = np.zeros((g.n, g.n), dtype=np.int64)
        for i in range(g.n):
            for j in range(g.n):
                d2 = (g.lage[i][0] - g.lage[j][0]) ** 2 + (g.lage[i][1] - g.lage[j][1]) ** 2
                r = isqrt(d2)
                kosten[i, j] = r + (r * r < d2)
        for u, v in g.kanten:
            adj[u].append(v)
            adj[v].append(u)
        self.adj = tuple(tuple(sorted(a)) for a in adj)
        self.cost = kosten


def bluetenkarte(i: int):
    """Karte i der Messreihe: 8 bis 14 Punkte, Reichweite 30, 40 oder 50 (reihum), Zufalls-Seed SEED_BLUETE + i."""
    n = 8 + i % 7
    reichweite = 30 + 10 * (i % 3)
    return I.karte(SEED_BLUETE + i, n, reichweite, I.EINS), reichweite


def miss_bluete(g):
    """Gewichteter Blossom (erst Paarzahl, dann Kosten) auf der Karte; prüft, dass seine Preise ein optimales Dual des LP
    „max Summe (größte Kosten + 1 - Kosten)·x, Grad <= 1, alle ungeraden Mengen, x(E) = Paarzahl“ sind."""
    sc = _Karte(g)
    erg = BQ.run(sc, maxcardinality=True, record=False)
    kanten = g.kanten
    k = len(erg.pairs)
    groesste = max(int(sc.cost[a, b]) for a, b in kanten)
    gewinn = [groesste + 1 - int(sc.cost[a, b]) for a, b in kanten]
    mitglieder = {bl.id: frozenset(bl.members) for bl in erg.blossoms}
    z = [(mitglieder[bid], wert) for bid, wert in erg.z if wert > 0]
    knotenpreise, mengenpreise, paarpreis = D.dual_aus_bluetenpreisen(erg.y, z)
    zulaessig, dualwert = D.pruefe_dual(kanten, gewinn, k, knotenpreise, mengenpreise, paarpreis)
    primal = sum(gewinn[kanten.index(tuple(sorted(p)))] for p in erg.pairs)
    lp = D.lp_feste_paarzahl(g.n, kanten, gewinn, k)
    assert lp is not None
    wert, mengen, preise_loeser = lp
    mehr, _ = LP.loese(g.n, kanten, [1] * len(kanten), mengen)
    assert abs(mehr - k) < 1e-6, "die Paarzahl ist nicht die größtmögliche"
    eigene = {s: p for s, p in mengenpreise}
    gleich = all(abs(preise_loeser[j] - eigene.get(s, 0.0)) < 1e-6 for j, s in enumerate(mengen))
    facetten = set(FA.facettenmengen(g.n, kanten))
    return {
        "optimal": zulaessig and abs(dualwert - primal) < 1e-9 and abs(wert - primal) < 1e-6,
        "gleiche_preise_wie_loeser": gleich,
        "mengen_mit_preis": len(z),
        "keine_facettenmenge": sum(sum(1 << v for v in s) not in facetten for s, _ in z),
        "beispiel": {"punkte": [list(p) for p in g.lage], "kanten": [list(e) for e in kanten], "gewinn": gewinn,
                     "kosten": [int(sc.cost[a, b]) for a, b in kanten], "paare": [list(p) for p in erg.pairs],
                     "y_doppelt": [int(v) for v in erg.y], "z": [[sorted(s), int(w)] for s, w in z], "k": k},
    }


def teil_bluete():
    summe = {"karten": 0, "optimales_dual": 0, "gleiche_preise_wie_loeser": 0, "karten_mit_mengenpreis": 0, "mengen_mit_preis": 0,
             "keine_facettenmenge": 0}
    beispiel = None
    for i in range(BLUETE_KARTEN):
        g, reichweite = bluetenkarte(i)
        m = miss_bluete(g)
        summe["karten"] += 1
        summe["optimales_dual"] += m["optimal"]
        summe["gleiche_preise_wie_loeser"] += m["gleiche_preise_wie_loeser"]
        summe["karten_mit_mengenpreis"] += m["mengen_mit_preis"] > 0
        summe["mengen_mit_preis"] += m["mengen_mit_preis"]
        summe["keine_facettenmenge"] += m["keine_facettenmenge"]
        # Beispiel der App: die erste Karte mit 10 bis 12 Punkten, mindestens zwei Mengen mit Preis und anderen Preisen als beim Löser
        if beispiel is None and 10 <= g.n <= 12 and m["mengen_mit_preis"] >= 2 and not m["gleiche_preise_wie_loeser"]:
            beispiel = {"seed": SEED_BLUETE + i, "n": g.n, "reichweite": reichweite, **m["beispiel"]}
    log("blüte", summe)
    return {"summe": summe, "beispiel": beispiel}


TEILE = {
    "haeufigkeit": teil_haeufigkeit, "regeln": teil_regeln, "gross": teil_gross, "facettenanteil": teil_facettenanteil,
    "facettenregel": teil_facettenregel, "tdi": teil_tdi, "bluete": teil_bluete,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--teil", choices=sorted(TEILE), action="append")
    args = ap.parse_args()
    namen = args.teil or list(TEILE)
    alt = json.loads(ZIEL.read_text(encoding="utf-8")) if ZIEL.exists() else {}
    neu = dict(alt)
    abweichungen = []
    for name in namen:
        start = time.perf_counter()
        wert = json.loads(json.dumps(TEILE[name]()))
        log(name, f"fertig in {time.perf_counter() - start:.0f} s")
        if args.check:
            if alt.get(name) != wert:
                abweichungen.append(name)
        else:
            neu[name] = wert
            ZIEL.write_text(json.dumps(neu, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    if args.check:
        if abweichungen:
            log("ABWEICHUNG in:", ", ".join(abweichungen))
            sys.exit(1)
        log(f"--check: {len(namen)} Abschnitte gleich mpt_tabellen.json")
    else:
        log("geschrieben:", ZIEL)


if __name__ == "__main__":
    main()
