"""Die duale Seite: ganzzahlige duale Lösungen (totale duale Ganzzahligkeit, TDI) und eine Prüfung von Mengenpreisen als Dualwerte.

Systeme (jeweils max w·x mit x >= 0):
* „mengen“: x(delta(v)) <= 1 und x(E[U]) <= (|U| - 1)/2 für alle ungeraden U mit |U| >= 3;
* „facetten“: nur die Zeilen, die eigene Facetten sind;
* „perfekt“: perfektes Matching, x(delta(v)) = 1 und x(E[U]) <= (|U| - 1)/2;
* „schnitt“: perfektes Matching in Schnittform, x(delta(v)) = 1 und x(delta(U)) >= 1 für ungerade U mit 3 <= |U| < n.
Eine Zeile ist (Koeffizienten, rechte Seite, Art) mit Art „<=“ oder „=“; Zeilen „>=“ werden mit -1 multipliziert."""

import itertools

import numpy as np

import mpt_aufzaehlen as AZ
import mpt_facetten as FA

SYSTEME = ("mengen", "facetten", "perfekt", "schnitt")
MAX_KNOTEN = 8            # so groß dürfen die Graphen der Dualrechnung sein
ZEITLIMIT = 3.0
OFFEN = "offen"        # das Programm wurde nicht zu Ende gerechnet (weder Lösung bewiesen noch Unzulässigkeit)


def alle_matchings(kanten) -> list:
    """Alle Matchings (Tupel von Kantennummern) durch Aufzählen; nur für kleine Graphen."""
    ergebnis = []

    def rek(start, belegt, gewaehlt):
        ergebnis.append(tuple(gewaehlt))
        for j in range(start, len(kanten)):
            u, v = kanten[j]
            if not (belegt >> u & 1 or belegt >> v & 1):
                rek(j + 1, belegt | 1 << u | 1 << v, gewaehlt + [j])

    rek(0, 0, [])
    return ergebnis


def bestes_gewicht(n: int, kanten, w, perfekt: bool):
    """Größtes Gewicht eines (perfekten) Matchings durch Aufzählen, oder None, wenn es kein perfektes gibt."""
    werte = [sum(w[j] for j in m) for m in alle_matchings(kanten) if not perfekt or 2 * len(m) == n]
    return max(werte) if werte else None


def system_zeilen(n: int, kanten, form: str) -> list:
    if form not in SYSTEME:
        raise ValueError(form)
    if n > MAX_KNOTEN:
        raise ValueError(f"Dualrechnung nur bis {MAX_KNOTEN} Knoten")
    mengen = [AZ.menge_aus_maske(int(m)) for m in AZ.ungerade_masken(n)[0]]
    knoten = range(n)
    perfekt = form in ("perfekt", "schnitt")
    if form == "facetten":
        knoten = FA.gradknoten(n, kanten)
        mengen = [AZ.menge_aus_maske(m) for m in FA.facettenmengen(n, kanten)]
    zeilen = [([1 if v in e else 0 for e in kanten], 1, "=" if perfekt else "<=") for v in knoten]
    for s in mengen:
        if form == "schnitt":
            if len(s) < n:
                zeilen.append(([-1 if (u in s) != (v in s) else 0 for u, v in kanten], -1, "<="))
        else:
            zeilen.append(([1 if (u in s and v in s) else 0 for u, v in kanten], (len(s) - 1) // 2, "<="))
    return zeilen


def duales(zeilen, w, ganzzahlig: bool, zeitlimit: float = ZEITLIMIT):
    """Das Dual min b·y mit A^T y >= w, y >= 0 für „<=“-Zeilen und y frei für „=“-Zeilen. Liefert (Wert, y) oder (None, None), wenn nichts
    bewiesen wurde (Zeitgrenze oder kein zulässiger Punkt)."""
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp

    a = np.array([z[0] for z in zeilen], dtype=float)
    b = np.array([z[1] for z in zeilen], dtype=float)
    unten = np.array([-np.inf if z[2] == "=" else 0.0 for z in zeilen])
    if ganzzahlig:
        res = milp(b, constraints=[LinearConstraint(a.T, np.array(w, dtype=float), np.inf)], integrality=np.ones(len(zeilen)),
                   bounds=Bounds(unten, np.inf), options={"mip_rel_gap": 0.0, "time_limit": zeitlimit})
    else:
        res = linprog(b, A_ub=-a.T, b_ub=-np.array(w, dtype=float),
                      bounds=[(None if v == -np.inf else v, None) for v in unten], method="highs-ds")
    if res.status != 0 or res.x is None:
        return None, None
    return float(res.fun), np.asarray(res.x)


def zwei_zeilen_beispiel():
    """Das System {x1 + x2 <= 0, x1 - x2 <= 0} ohne und mit der überflüssigen Zeile x1 <= 0, Ziel (1, 0): gleiche Punktmenge, aber nur mit der
    dritten Zeile gibt es ein ganzzahliges Dual. Liefert (ohne, mit) als (LP-Dual y, ganzzahliger Dualwert oder None)."""
    ohne = [([1, 1], 0, "<="), ([1, -1], 0, "<=")]
    mit = ohne + [([1, 0], 0, "<=")]
    ergebnis = []
    for zeilen in (ohne, mit):
        a = np.array([z[0] for z in zeilen], dtype=float)
        # y^T A = c (nicht >=), weil x hier keine Vorzeichenbedingung hat
        ergebnis.append((_gleichungsdual(a, np.array([1.0, 0.0]), False), _gleichungsdual(a, np.array([1.0, 0.0]), True)))
    return tuple(ergebnis)


def _gleichungsdual(a, c, ganzzahlig: bool):
    """y >= 0 mit y^T A = c und b = 0: irgendeine zulässige Lösung (hat dann den Wert 0), None bei bewiesener Unzulässigkeit, sonst OFFEN."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    res = milp(np.zeros(a.shape[0]), constraints=[LinearConstraint(a.T, c, c)], integrality=np.full(a.shape[0], 1 if ganzzahlig else 0),
               bounds=Bounds(0, 10), options={"mip_rel_gap": 0.0, "time_limit": ZEITLIMIT})
    if res.status == 2:
        return None
    return OFFEN if res.status != 0 or res.x is None else tuple(float(round(v, 9)) for v in res.x)


def ziehe_zielgewichte(rng, m: int, lo: int, hi: int) -> list:
    """Gleichverteilte ganzzahlige Zielgewichte aus lo .. hi."""
    return [lo + rng.below(hi - lo + 1) for _ in range(m)]


def vollstaendiger_graph(n: int) -> tuple:
    return tuple(itertools.combinations(range(n), 2))


# --- Mengenpreise als Dualwerte -------------------------------------------------------------------------------------------------------------

def lp_feste_paarzahl(n: int, kanten, w, k: int):
    """max w·x mit x >= 0, x(delta(v)) <= 1, allen ungeraden Mengen und x(E) = k. Liefert (Wert, Mengen, Dualwerte der Mengenzeilen) oder None."""
    from scipy.optimize import linprog

    mengen = [AZ.menge_aus_maske(int(m)) for m in AZ.ungerade_masken(n)[0]]
    zeilen = [[1 if v in e else 0 for e in kanten] for v in range(n)]
    rechts = [1] * n
    for s in mengen:
        zeilen.append([1 if (a in s and b in s) else 0 for a, b in kanten])
        rechts.append((len(s) - 1) // 2)
    res = linprog(-np.array(w, dtype=float), A_ub=np.array(zeilen), b_ub=rechts, A_eq=np.ones((1, len(kanten))), b_eq=[k],
                  bounds=(0, None), method="highs-ds")
    if res.status != 0:
        return None
    return float(-res.fun), tuple(mengen), tuple(float(v) for v in -res.ineqlin.marginals[n:])


def dual_aus_bluetenpreisen(y_doppelt, z):
    """Aus den (verdoppelten) Knotenpreisen eines Blossom-Laufs und den Mengenpreisen z = [(Menge, Preis)]: mit u = y/2 und delta = min u die
    Werte (u - delta je Knoten, z je Menge, 2·delta für die Gleichung x(E) = k)."""
    u = [v / 2 for v in y_doppelt]
    delta = min(u)
    return tuple(v - delta for v in u), tuple((frozenset(s), float(p)) for s, p in z), 2 * delta


def pruefe_dual(kanten, w, k: int, knotenpreise, mengenpreise, paarpreis, tol: float = 1e-9):
    """Prüft die duale Zulässigkeit (Knotenpreise >= 0, Mengenpreise >= 0, jede Kante gedeckt) und liefert (zulässig, Dualwert)."""
    zulaessig = all(y >= -tol for y in knotenpreise) and all(p >= -tol and len(s) % 2 == 1 for s, p in mengenpreise)
    for j, (a, b) in enumerate(kanten):
        links = knotenpreise[a] + knotenpreise[b] + paarpreis + sum(p for s, p in mengenpreise if a in s and b in s)
        zulaessig = zulaessig and links >= w[j] - tol
    wert = sum(knotenpreise) + sum(p * ((len(s) - 1) // 2) for s, p in mengenpreise) + paarpreis * k
    return bool(zulaessig), float(wert)
