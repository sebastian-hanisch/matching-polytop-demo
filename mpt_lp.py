"""Das LP: max w·x mit x >= 0, den Gradschranken und den nachgeladenen Ungleichungen ungerader Mengen. Löser HiGHS, dualer Simplex.

Der duale Simplex liefert eine Ecke; welche Ecke bei mehreren Optima erscheint, hängt am Löser. `scipy` wird erst beim ersten Lauf geladen."""

import numpy as np

GANZ_TOL = 1e-5


def grad_zeilen(n: int, kanten):
    """Eine Zeile x(delta(v)) <= 1 je Knoten, als (Zeilennummern, Spaltennummern) der Einsen."""
    zeilen = [u for u, _ in kanten] + [v for _, v in kanten]
    spalten = list(range(len(kanten))) * 2
    return zeilen, spalten


def mengen_zeile(kanten, menge):
    """Ungleichung x(E[U]) <= (|U| - 1) / 2 einer ungeraden Menge U: (Spalten mit Koeffizient 1, rechte Seite)."""
    u_menge = set(menge)
    if len(u_menge) % 2 == 0:
        raise ValueError("die Menge muss ungerade viele Knoten haben")
    return [j for j, (a, b) in enumerate(kanten) if a in u_menge and b in u_menge], (len(u_menge) - 1) // 2


def baue_matrix(n: int, kanten, mengen):
    """Dünne Ungleichungsmatrix und rechte Seite: erst die Gradschranken, dann je Menge eine Zeile."""
    from scipy.sparse import csr_matrix

    zeilen, spalten = grad_zeilen(n, kanten)
    rechts = [1.0] * n
    for k, menge in enumerate(mengen):
        spalten_menge, grenze = mengen_zeile(kanten, menge)
        zeilen += [n + k] * len(spalten_menge)
        spalten += spalten_menge
        rechts.append(float(grenze))
    matrix = csr_matrix((np.ones(len(zeilen)), (zeilen, spalten)), shape=(len(rechts), len(kanten)))
    return matrix, np.array(rechts)


def loese(n: int, kanten, gewichte, mengen=()):
    """LP-Wert und eine optimale Ecke x. Ohne Kanten ist der Wert 0."""
    if len(kanten) == 0:
        return 0.0, np.zeros(0)
    from scipy.optimize import linprog

    matrix, rechts = baue_matrix(n, kanten, mengen)
    res = linprog(-np.array(gewichte, dtype=float), A_ub=matrix, b_ub=rechts, bounds=(0, None), method="highs-ds")
    if res.status != 0:
        raise RuntimeError(f"LP nicht gelöst: {res.message}")
    return float(-res.fun), np.asarray(res.x)


def ist_ganzzahlig(x, tol: float = GANZ_TOL) -> bool:
    x = np.asarray(x, dtype=float)
    return bool(np.all(np.abs(x - np.round(x)) < tol))


def ist_halbzahlig(x, tol: float = GANZ_TOL) -> bool:
    """Alle Werte sind Vielfache von 1/2."""
    return ist_ganzzahlig(2 * np.asarray(x, dtype=float), 2 * tol)
