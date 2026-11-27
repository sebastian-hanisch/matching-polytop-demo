"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange); dieselbe Instanz hat in jeder Ansicht dieselben Knotenlagen."""

from math import cos, pi, sin

import plotly.graph_objects as go

import mpt_constants as C
from mpt_evaluation import bruch

Z_LAGE = (50.0, -28.0)      # Lage des Zusatzknotens z im Hilfsgraphen


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _leinwand(fig, height, y_unten=-10.0):
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=5, b=5), showlegend=True,
                      legend=dict(orientation="h", y=-0.02, x=0), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(range=[-10, 110], visible=False)
    fig.update_yaxes(range=[y_unten, 110], visible=False)
    return lock_axes(fig)


def _huelle(punkte):
    """Konvexe Hülle (monotone Kette); Punkte als (x, y)."""
    pts = sorted(set(punkte))
    if len(pts) <= 2:
        return pts

    def kreuz(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    unten, oben = [], []
    for p in pts:
        while len(unten) >= 2 and kreuz(unten[-2], unten[-1], p) <= 0:
            unten.pop()
        unten.append(p)
    for p in reversed(pts):
        while len(oben) >= 2 and kreuz(oben[-2], oben[-1], p) <= 0:
            oben.pop()
        oben.append(p)
    return unten[:-1] + oben[:-1]


def mengen_umriss(lage, menge, rand: float = 5.0):
    """Gerundeter Umriss um die Knoten einer Menge: Hülle von Kreisen um die Knoten; als geschlossene Linie."""
    punkte = [(lage[v][0] + rand * cos(2 * pi * k / 12), lage[v][1] + rand * sin(2 * pi * k / 12)) for v in menge for k in range(12)]
    h = _huelle(punkte)
    return [p[0] for p in h] + [h[0][0]], [p[1] for p in h] + [h[0][1]]


def _linien(paare, lage):
    xs, ys = [], []
    for u, v in paare:
        xs += [lage[u][0], lage[v][0], None]
        ys += [lage[u][1], lage[v][1], None]
    return xs, ys


def _beschriftung(fig, x, y, text, farbe="#444"):
    fig.add_annotation(x=x, y=y, text=text, showarrow=False, bgcolor="rgba(255,255,255,0.88)", font=dict(size=12, color=farbe), borderpad=1)


def _zwischen(lage, u, v, t=0.42):
    return lage[u][0] + t * (lage[v][0] - lage[u][0]), lage[u][1] + t * (lage[v][1] - lage[u][1])


def _knoten(fig, g, lage=None):
    lage = lage or g.lage
    mit_namen = g.n <= C.NAMEN_BIS
    fig.add_trace(go.Scatter(
        x=[p[0] for p in lage[:g.n]], y=[p[1] for p in lage[:g.n]], mode="markers+text" if mit_namen else "markers",
        text=list(g.namen) if mit_namen else None, textposition="middle center", textfont=dict(color="white", size=12),
        marker=dict(size=22 if mit_namen else 9, color=C.COLOR_KNOTEN), customdata=list(g.namen), hovertemplate="Knoten %{customdata}<extra></extra>",
        showlegend=False, name="Knoten"))


def _mengen(fig, lage, mengen, farbe, name, gefuellt):
    for i, m in enumerate(mengen):
        xs, ys = mengen_umriss(lage, m)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=farbe, width=2 if gefuellt else 1, dash="solid" if gefuellt else "dot"),
                                 fill="toself" if gefuellt else None, fillcolor="rgba(142,68,173,0.10)" if gefuellt else None,
                                 hoverinfo="skip", name=name, legendgroup=name, showlegend=i == 0))


def build_graph(g, x=None, neu=(), alt=(), markiert=(), height=470):
    """Graph mit LP-Werten: x = 1 durchgezogen grün, 0 < x < 1 gestrichelt orange (als Bruch beschriftet), x = 0 grau. `neu`: in diesem Schritt
    nachgeladene Mengen (violett), `alt`: frühere (grau gepunktet), `markiert`: eine ausgewählte Menge (wie „neu“, anderer Name)."""
    fig = go.Figure()
    _mengen(fig, g.lage, alt, C.COLOR_MENGE_ALT, "frühere Mengen", False)
    _mengen(fig, g.lage, neu, C.COLOR_MENGE_NEU, "neu in diesem Schritt", True)
    _mengen(fig, g.lage, markiert, C.COLOR_MENGE_NEU, "gewählte Menge", True)
    werte = list(x) if x is not None else [0.0] * g.m
    null = [e for e, w in zip(g.kanten, werte) if w <= 1e-6]
    eins = [e for e, w in zip(g.kanten, werte) if w >= 1 - 1e-6]
    brueche = [(j, e, w) for j, (e, w) in enumerate(zip(g.kanten, werte)) if 1e-6 < w < 1 - 1e-6]
    zeige_null = g.m <= C.ZEICHNE_ALLE_KANTEN_BIS
    if null and zeige_null:
        xs, ys = _linien(null, g.lage)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C.COLOR_KANTE_NULL, width=1), hoverinfo="skip",
                                 name="Kante" if x is None else "x = 0"))
    if eins:
        xs, ys = _linien(eins, g.lage)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C.COLOR_KANTE_EINS, width=5), hoverinfo="skip", name="x = 1"))
    if brueche:
        xs, ys = _linien([e for _, e, _ in brueche], g.lage)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C.COLOR_KANTE_BRUCH, width=3, dash="dash"), hoverinfo="skip",
                                 name="0 < x < 1"))
    if g.m <= C.GEWICHTE_BESCHRIFTEN_BIS:
        for (u, v), w, gew in zip(g.kanten, werte, g.gewichte):
            mx, my = _zwischen(g.lage, u, v)
            if x is not None and 1e-6 < w < 1 - 1e-6:
                _beschriftung(fig, mx, my, f"x = {bruch(w)} (w {gew})", "#B35A1F")
            else:
                _beschriftung(fig, mx, my, f"w {gew}")
    elif len(brueche) <= 30:
        for _, (u, v), w in brueche:
            mx, my = _zwischen(g.lage, u, v, 0.5)
            _beschriftung(fig, mx, my, bruch(w), "#B35A1F")
    if g.m <= C.ZEICHNE_ALLE_KANTEN_BIS:
        mitten = [_zwischen(g.lage, u, v, 0.5) for u, v in g.kanten]
        text = [f"{g.namen[u]}–{g.namen[v]}: Gewicht {gew}" + (f", x = {bruch(w)}" if x is not None else "")
                for (u, v), gew, w in zip(g.kanten, g.gewichte, werte)]
        fig.add_trace(go.Scatter(x=[p[0] for p in mitten], y=[p[1] for p in mitten], mode="markers", marker=dict(size=10, opacity=0),
                                 hovertext=text, hoverinfo="text", showlegend=False, name="Kanten"))
    _knoten(fig, g)
    return _leinwand(fig, height)


def build_hilfsgraph(g, kapazitaeten, seite=None, height=430):
    """Hilfsgraph des Matchings mit dem Zusatzknoten z; Kanten mit Kapazität über 0 beschriftet. `seite`: Knotenmenge des markierten Schnitts."""
    lage = list(g.lage) + [Z_LAGE]
    fig = go.Figure()
    if seite:
        xs, ys = mengen_umriss(lage, seite)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C.COLOR_SCHNITT, width=2), fill="toself",
                                 fillcolor="rgba(192,57,43,0.08)", hoverinfo="skip", name="markierter Schnitt (Menge U)"))
    positiv = [(u, v, c) for u, v, c in kapazitaeten if c > 1e-9]
    xs, ys = _linien([(u, v) for u, v, _ in positiv], lage)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#7f7f7f", width=1.5), hoverinfo="skip", name="Kante mit Kapazität > 0"))
    if len(positiv) <= 30:
        for u, v, c in positiv:
            mx, my = _zwischen(lage, u, v)
            _beschriftung(fig, mx, my, bruch(c))
    _knoten(fig, g, lage)
    fig.add_trace(go.Scatter(x=[Z_LAGE[0]], y=[Z_LAGE[1]], mode="markers+text", text=["z"], textfont=dict(color="white", size=13),
                             marker=dict(size=24, color="#555555", symbol="square"), hovertemplate="Zusatzknoten z<extra></extra>",
                             showlegend=False, name="z"))
    return _leinwand(fig, height, y_unten=-38.0)


def build_baum(g, gruppen, eltern, gewichte, markiert_kind=None, height=430):
    """Gomory-Hu-Baum auf denselben Lagen: zusammengezogene Knoten liegen im Schwerpunkt ihrer Gruppe; Kantenbeschriftung = Schnittwert."""
    lage = list(g.lage) + [Z_LAGE]
    orte, namen = [], []
    for gruppe in gruppen:
        orte.append((sum(lage[v][0] for v in gruppe) / len(gruppe), sum(lage[v][1] for v in gruppe) / len(gruppe)))
        namen.append(",".join("z" if v == g.n else g.namen[v] for v in gruppe))
    fig = go.Figure()
    kanten = [(i, p) for i, p in enumerate(eltern) if p >= 0]
    normal = [(i, p) for i, p in kanten if i != markiert_kind]
    if normal:
        xs, ys = _linien(normal, orte)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#7f7f7f", width=2), hoverinfo="skip", name="Baumkante"))
    if markiert_kind is not None:
        xs, ys = _linien([(i, p) for i, p in kanten if i == markiert_kind], orte)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C.COLOR_SCHNITT, width=5), hoverinfo="skip",
                                 name="Baumkante des markierten Schnitts"))
    for i, p in kanten:
        mx, my = _zwischen(orte, i, p, 0.5)
        _beschriftung(fig, mx, my, bruch(gewichte[i]), C.COLOR_SCHNITT if i == markiert_kind else "#444")
    fig.add_trace(go.Scatter(x=[o[0] for o in orte], y=[o[1] for o in orte], mode="markers+text", text=namen, textposition="middle center",
                             textfont=dict(color="white", size=11), marker=dict(size=26, color=C.COLOR_KNOTEN),
                             hovertemplate="%{text}<extra></extra>", showlegend=False, name="Baumknoten"))
    return _leinwand(fig, height, y_unten=-38.0)


def build_stufen(schritte, optimum, aktuell):
    """LP-Wert nach jedem Schritt; das Optimum als gestrichelte Linie, der gewählte Schritt als Raute."""
    xs = list(range(len(schritte)))
    ys = [s.wert for s in schritte]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines+markers", line=dict(color=C.COLOR_LINIE, width=2), name="LP-Wert",
                               hovertemplate="Schritt %{x}: %{y:.4f}<extra></extra>"))
    if optimum is not None:
        fig.add_trace(go.Scatter(x=[0, max(1, len(xs) - 1)], y=[optimum, optimum], mode="lines",
                                 line=dict(color=C.COLOR_OPTIMUM, dash="dash"), name="Optimum", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[aktuell], y=[ys[aktuell]], mode="markers", marker=dict(size=14, symbol="diamond", color=C.COLOR_MENGE_NEU),
                             name="gewählter Schritt", hoverinfo="skip"))
    unten = min(ys + ([optimum] if optimum is not None else []))
    oben = max(ys)
    luft = max(0.5, 0.15 * (oben - unten))
    fig.update_xaxes(title_text="Schritt (Runde)", range=[-0.3, max(1, len(xs) - 1) + 0.3], dtick=max(1, (len(xs) - 1) // 10))
    fig.update_yaxes(title_text="LP-Wert", range=[unten - luft, oben + luft])
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_regelverteilung(zeile, zaehlstand, spalten, namen, height=380):
    """Kastendiagramm: je Auswahlregel die Zahl der Ungleichungen über alle Graphen mit Wertlücke (logarithmische Achse)."""
    fig = go.Figure()
    for s in spalten:
        werte = zeile["spalten"][s][zaehlstand]["werte"]
        fig.add_trace(go.Box(y=werte, name=namen[s], boxpoints=False, marker_color=C.COLOR_LINIE, showlegend=False,
                             hovertemplate="%{y}<extra></extra>"))
    fig.update_yaxes(type="log", title_text="Ungleichungen (logarithmisch)")
    fig.update_xaxes(tickangle=-25)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)
