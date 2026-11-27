"""Referenz ohne LP-Ungleichungen: das beste Matching aus einem ganzzahligen Programm (HiGHS-MILP, nur Gradschranken, x in {0, 1}), mit Zeitgrenze.

Das ist der vom Nachladen unabhängige Rechenweg für das Optimum; läuft die Zeitgrenze ab, heißt das Ergebnis „nicht bestimmt“."""

import numpy as np

import mpt_lp as LP

ZEITLIMIT = 5.0


def ist_matching(n: int, kanten, auswahl) -> bool:
    """Unabhängiger Prüfer: gültige Kantennummern, keine doppelt, kein Knoten zweimal."""
    auswahl = list(auswahl)
    if len(set(auswahl)) != len(auswahl) or any(not 0 <= j < len(kanten) for j in auswahl):
        return False
    enden = [v for j in auswahl for v in kanten[j]]
    return len(enden) == len(set(enden))


def optimum_milp(n: int, kanten, gewichte, zeitlimit: float = ZEITLIMIT):
    """(Wert, Kantennummern) eines besten Matchings oder (None, None), wenn der Löser die Optimalität nicht bewiesen hat."""
    if len(kanten) == 0:
        return 0, ()
    from scipy.optimize import Bounds, LinearConstraint, milp

    matrix, rechts = LP.baue_matrix(n, kanten, ())
    res = milp(-np.array(gewichte, dtype=float), constraints=[LinearConstraint(matrix, -np.inf, rechts)],
               integrality=np.ones(len(kanten)), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0, "time_limit": zeitlimit})
    if res.status != 0 or res.x is None:
        return None, None
    auswahl = tuple(int(j) for j in np.flatnonzero(res.x > 0.5))
    if not ist_matching(n, kanten, auswahl):
        return None, None
    return int(sum(gewichte[j] for j in auswahl)), auswahl


def auswahl_aus_loesung(n: int, kanten, x):
    """Kantennummern einer ganzzahligen LP-Lösung, falls sie ein Matching ist, sonst None."""
    if not LP.ist_ganzzahlig(x):
        return None
    auswahl = tuple(j for j, wert in enumerate(x) if wert > 0.5)
    return auswahl if ist_matching(n, kanten, auswahl) else None
