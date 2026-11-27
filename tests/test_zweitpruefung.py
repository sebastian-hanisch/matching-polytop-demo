"""Zweite Prüfwege für eingefrorene Aussagen, die sonst nur auf `scipy.optimize.milp` beruhen: die Zählungen „mit Wertlücke“ der Häufigkeitsreihen mit
networkx (Blossom-Verfahren, ganze Zahlen) und die ganzzahligen Dualwerte der Schnittform: jedes „ja“ wird an der gelieferten Lösung nachgerechnet,
jedes „nein“ mit SCIP (OR-Tools) als zweitem Löser."""

import numpy as np
import pytest

import mpt_dual as D
import mpt_evaluation as E
import mpt_instanzen as I
import mpt_lp as LP
import mpt_messreihen as M
from mpt_rng import SplitMix64


@pytest.mark.parametrize("zeile", M.ZEILEN_HAEUFIGKEIT, ids=[z[0] for z in M.ZEILEN_HAEUFIGKEIT])
def test_zahl_der_graphen_mit_wertluecke_mit_networkx(zeile):
    nx = pytest.importorskip("networkx")
    key, familie, n, param, gewichtsart = zeile
    mit_luecke = 0
    for i in range(M.ANZAHL_HAEUFIGKEIT):
        g = M.instanz(familie, M.SEED_HAEUFIGKEIT + i, n, param, gewichtsart)
        graph = nx.Graph()
        graph.add_weighted_edges_from((u, v, w) for (u, v), w in zip(g.kanten, g.gewichte))
        optimum = sum(graph[u][v]["weight"] for u, v in nx.max_weight_matching(graph))
        wert, _ = LP.loese(g.n, g.kanten, g.gewichte)
        mit_luecke += M.hat_luecke(wert, optimum)
    assert mit_luecke == E.tabellen()["haeufigkeit"][key]["mit_luecke"]


def _scip_dualwert(zeilen, w) -> float:
    """min b·y mit A^T y >= w, y ganzzahlig, y >= 0 für „<=“-Zeilen und frei für „=“-Zeilen, mit SCIP."""
    pywraplp = pytest.importorskip("ortools.linear_solver.pywraplp")
    loeser = pywraplp.Solver.CreateSolver("SCIP")
    u = loeser.infinity()
    y = [loeser.IntVar(-u if art == "=" else 0, u, f"y{i}") for i, (_, _, art) in enumerate(zeilen)]
    for j, gewicht in enumerate(w):
        loeser.Add(sum(a[j] * y[i] for i, (a, _, _) in enumerate(zeilen) if a[j]) >= gewicht)
    loeser.Minimize(sum(b * y[i] for i, (_, b, _) in enumerate(zeilen) if b))
    loeser.SetTimeLimit(60_000)
    assert loeser.Solve() == pywraplp.Solver.OPTIMAL
    return loeser.Objective().Value()


@pytest.mark.parametrize("graph,gew,lo,hi,versuche", [("K4", "eins", 1, 1, 1), ("K4", "0..3", 0, 3, 200), ("K6", "eins", 1, 1, 1),
                                                    ("K6", "0..3", 0, 3, 200)])
def test_ganzzahlige_duale_der_schnittform_mit_zweitem_pruefweg(graph, gew, lo, hi, versuche):
    import mpt_make_tables as W

    gi = [name for name, _, _ in W.TDI_GRAPHEN].index(graph)
    wi = [name for name, _, _ in W.TDI_GEWICHTE].index(gew)
    n = int(graph[1])
    kanten = D.vollstaendiger_graph(n)
    zeilen = D.system_zeilen(n, kanten, "schnitt")
    a = np.array([z[0] for z in zeilen])
    ja = 0
    for t in range(versuche):
        w = D.ziehe_zielgewichte(SplitMix64(W.SEED_TDI_GEWICHT + 100000 * gi + 10000 * wi + t), len(kanten), lo, hi)
        bestes = D.bestes_gewicht(n, kanten, w, True)
        wert, y = D.duales(zeilen, w, True, zeitlimit=20)
        assert wert is not None
        if abs(wert - bestes) < 1e-6:        # „ja“: die gelieferte Lösung in ganzen Zahlen nachrechnen
            ganz = np.rint(y).astype(int)
            assert np.abs(y - ganz).max() < 1e-6 and (a.T @ ganz >= np.array(w)).all() and sum(b * int(v) for (_, b, _), v in zip(zeilen, ganz)) == bestes
            assert all(v >= 0 for (_, _, art), v in zip(zeilen, ganz) if art != "=")
            ja += 1
        else:                                # „nein“: der zweite Löser findet ebenfalls keinen besseren ganzzahligen Dualwert
            assert _scip_dualwert(zeilen, w) == pytest.approx(wert, abs=1e-6) and wert > bestes + 0.5
    assert ja == E.tdi_zeile(graph, "schnitt", gew)["ganzzahlig_gleich_gut"]


class _Antwort:
    def __init__(self, status):
        self.status, self.x, self.fun, self.message = status, None, None, "Ersatzlöser"


def test_zwei_zeilen_dual_trennt_unzulaessig_von_zeitgrenze(monkeypatch):
    """Status 2 heißt „kein ganzzahliges Dual“, ein Zeitlimit (Status 1) heißt „nicht bestimmt“."""
    import scipy.optimize

    a, c = np.array([[1.0, 1.0], [1.0, -1.0]]), np.array([1.0, 0.0])
    for status, erwartet in ((2, None), (1, D.OFFEN)):
        monkeypatch.setattr(scipy.optimize, "milp", lambda *args, _s=status, **kw: _Antwort(_s))
        assert D._gleichungsdual(a, c, True) == erwartet
