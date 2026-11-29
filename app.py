"""Matching-Polytop: eine Familie von Ungleichungen genügt - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Das LP mit den Gradschranken, das Nachladen der Ungleichungen ungerader Mengen (Aufzählen, Padberg–Rao mit Gomory-Hu-Baum, Komponentenregel),
die Facettenregel und die duale Seite.

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import mpt_aufzaehlen as AZ
import mpt_constants as C
import mpt_dual as D
import mpt_evaluation as E
import mpt_lp as LP
import mpt_nachladen as N
import mpt_pdf_export as PDF
import mpt_presets as P
import mpt_trennung as T
import mpt_visualization as V
from mpt_layout import dunkles_design, kopf_css
from mpt_rng import SplitMix64

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Matching-Polytop – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner="Rechne das Nachladen (höchstens wenige Sekunden) …")
def _analyse(settings):
    return E.analyse(settings)


@st.cache_data(show_spinner="Rechne die Auswahlregel (höchstens etwa 3 Sekunden) …")
def _regel_neu(settings, regel):
    return E.regel_lauf(_analyse(settings).graph, regel, settings.seed)


def _regel(settings, regel):
    """Padberg–Rao, alle je Runde, hat die Hauptansicht schon gerechnet; die übrigen Regeln rechnen getrennt."""
    return _analyse(settings).lauf if regel == N.PR_ALLE else _regel_neu(settings, regel)


@st.cache_data(show_spinner=False)
def _facetten(settings):
    return E.facettenbild(_analyse(settings).graph)


@st.cache_data(show_spinner=False)
def _hantel_spur(regel):
    g = E.I.hantel()
    lauf = N.lauf(g.n, g.kanten, g.gewichte, regel, rng=SplitMix64(E.ZUFALLSWAHL_BASIS))
    teile = [", ".join(E.mengen_name(g, m) for m in s.neu) for s in lauf.schritte[1:]]
    return " → ".join(teile) if teile else "nichts"


@st.cache_data(show_spinner=False)
def _tdi(n, system, gewichte):
    return E.tdi_einzelfall(n, system, list(gewichte))


@st.cache_data(show_spinner="Prüfe die Preise am LP mit allen ungeraden Mengen …")
def _bluete():
    return E.pruefe_bluete()


@st.cache_data(show_spinner=False)
def _zwei_zeilen():
    return D.zwei_zeilen_beispiel()


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in mpt_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Matching-Polytop: eine Familie von Ungleichungen genügt")
st.markdown(
    """
Ein **Matching** ist eine Auswahl von Kanten, bei der kein **Knoten** zweimal vorkommt; gesucht ist hier das mit dem **größten Gewicht** (nicht unbedingt perfekt).
Das LP, das nur verlangt, dass an jedem Knoten höchstens ein Partner steht (**Gradschranken**), kann auf Graphen mit ungeraden Kreisen eine **gebrochene** Lösung
mit zu hohem Wert liefern. Es fehlen die **Ungleichungen der ungeraden Mengen**; mit ihnen ist die Beschreibung für jeden Graphen vollständig (Edmonds).
Hier werden sie **nachgeladen**: Welche braucht man, wie findet man sie ohne alle aufzuzählen, und wovon hängt ab, wie viele es werden?

Weiter unten: die Experimente 1 bis 6, der Abschnitt **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert das Nachladen", expanded=True):
    st.markdown(
        """
1. **LP lösen:** größtes Gewicht mit $0 \\le x_e$ und höchstens Summe 1 an jedem Knoten (das ist die **LP-Relaxierung**: x darf gebrochen sein). Der Löser (HiGHS, dualer Simplex) liefert eine **Ecke** des erlaubten Bereichs; sie kann Kanten mit ½ enthalten.
2. **Trennen:** eine verletzte Ungleichung suchen. In einer Knotenmenge $U$ mit ungerade vielen Knoten passen höchstens $(|U|-1)/2$ Paare, also muss die Summe der $x_e$ innerhalb von $U$ höchstens so groß sein.
3. **Zufügen und neu lösen,** bis das Trennen nichts mehr findet.
4. **Warum das am Ziel endet:** Mit allen ungeraden Mengen beschreiben die Ungleichungen die **ganzzahlige Hülle** (alle Ecken sind Matchings, Edmonds). Findet eine **exakte** Trennung nichts mehr, liegt die Ecke des LP in dieser Hülle und ist dann auch eine Ecke der Hülle, also ein Matching.

Eine **Facette** ist eine Ungleichung, die in keiner Beschreibung der Hülle fehlen darf. Die **Lücke** ist (LP-Wert − Optimum) / Optimum.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

P.load_permalink_settings()
P.init_session_state_defaults()


def _regler(state_key, zeichne):
    """Ein ausblendbarer Regler: Zustand vorbereiten, zeichnen, Wert merken."""
    P.seed_widget(state_key)
    wert = zeichne()
    P.merke(state_key)
    return wert


with st.sidebar:
    P.sidebar_presets()
    st.header("⚙️ Einstellungen")
    familie = st.selectbox("Graph", C.FAMILIEN, format_func=C.FAMILIEN_NAMEN.get, key="familie_select")
    st.caption(C.FAMILIEN_HILFE[familie])
    n, p, r, gw, kw, seed = (P.SETTING_SPECS[k].default for k in ("n_slider", "p_slider", "r_slider", "gw_select", "kw_select", "seed_input"))
    if familie in C.ZUFALLSFAMILIEN:
        n = _regler("n_slider", lambda: st.slider("Knoten n", *P.bounds("n_slider"), key="n_slider",
                                                  help="Aufzählregeln und die Prüfung aller ungeraden Mengen auf Facetten gibt es bis 15 Knoten."))
        if familie == "gnp":
            p = _regler("p_slider", lambda: st.slider("Kantenwahrscheinlichkeit p in %", *P.bounds("p_slider"), step=C.P_STEP, key="p_slider",
                                                      help="Bei n = 81 und p = 5 % hat jeder Knoten im Mittel 4 Nachbarn."))
            gw = _regler("gw_select", lambda: st.selectbox("Gewichte", E.I.GEWICHTE_GNP, format_func=C.GEWICHTE_NAMEN.get, key="gw_select",
                                                           help="Ganze Zahlen je Kante, gleichverteilt im angegebenen Bereich."))
        else:
            r = _regler("r_slider", lambda: st.slider("Reichweite", *P.bounds("r_slider"), step=C.R_STEP, key="r_slider",
                                                      help="Größter Abstand zweier verbundener Punkte (Quadrat mit Seitenlänge 100)."))
            kw = _regler("kw_select", lambda: st.selectbox("Gewichte", E.I.GEWICHTE_KARTE, format_func=C.GEWICHTE_NAMEN.get, key="kw_select",
                                                           help="Nähe: 1 + Reichweite − aufgerundeter Abstand."))
        seed = _regler("seed_input", lambda: st.number_input("Zufalls-Seed", *P.bounds("seed_input"), key="seed_input", step=1))
        st.button("🎲 Neuen Graphen erzeugen", width="stretch", on_click=P.randomize_seed)

werte = {"familie_select": familie}
for state_key, wert in (("n_slider", n), ("p_slider", p), ("r_slider", r), ("gw_select", gw), ("kw_select", kw), ("seed_input", seed)):
    if state_key in P.SICHTBAR.get(familie, ()):
        werte[state_key] = wert
P.sync_query_params(werte)
for key in ("n", "p", "r", "gw", "kw", "seed"):
    spec_key = P.PRESET_KEYS[key]
    if spec_key not in werte and P.SETTING_SPECS[spec_key].url_param in st.query_params:
        del st.query_params[P.SETTING_SPECS[spec_key].url_param]

settings = E.Settings(familie, int(n), int(p), int(r), gw, kw, int(seed)).bereinigt()
schluessel = "-".join(str(v) for v in (settings.familie, settings.n, settings.p, settings.r, settings.gw, settings.kw, settings.seed))
a = _analyse(settings)
g = a.graph
if settings.familie in C.ZUFALLSFAMILIEN:
    graph_text = (f"{C.FAMILIEN_NAMEN[settings.familie]}, n = {settings.n}, "
                  + (f"p = {settings.p} %" if settings.familie == "gnp" else f"Reichweite {settings.r}")
                  + f", Gewichte {C.GEWICHTE_NAMEN[settings.gw if settings.familie == 'gnp' else settings.kw]}, Zufalls-Seed {settings.seed}")
else:
    graph_text = C.FAMILIEN_NAMEN[settings.familie]

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 1. Was fehlt dem Grad-LP?")
st.caption(f"{graph_text}: {g.n} Knoten, {g.m} Kanten. Nachgeladen wird mit **Padberg–Rao, alle je Runde** (Experiment 5 erklärt das Verfahren).")
for text in a.fehler:
    st.error(f"Prüfung fehlgeschlagen: {text}.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("LP-Wert (nur Gradschranken)", E.zahl(a.grad_wert))
m2.metric("Optimum (bestes Matching)" if a.quelle != "milp" else "Optimum laut HiGHS-MILP", E.zahl(a.optimum) if a.optimum is not None else "nicht bestimmt")
m3.metric("Lücke", E.prozent(a.luecke, 2) if a.luecke is not None else "–", help="(LP-Wert − Optimum) / Optimum mit nur den Gradschranken.")
m4.metric("Nachgeladene Ungleichungen", a.lauf.anzahl, help=f"In {a.lauf.runden} Runden.")
art, verdikt1 = E.verdict_luecke(a.grad_wert, a.optimum, LP.ist_ganzzahlig(a.grad_x), a.lauf.anzahl, a.lauf.runden, a.lauf.status,
                                 LP.ist_ganzzahlig(a.lauf.x))
getattr(st, art)(verdikt1)

if a.lauf.runden >= 1:
    schritt = st.slider("Schritt (Runde des Nachladens)", 0, a.lauf.runden, 0, key=f"schritt_{schluessel}",
                        help="Schritt 0 ist das LP mit nur den Gradschranken.")
else:
    schritt = 0
    st.caption("Das Nachladen braucht hier keine Runde: das LP mit den Gradschranken hat schon eine Lösung, an der nichts verletzt ist.")
aktuell = a.lauf.schritte[schritt]
alt = [m for s in a.lauf.schritte[:schritt] for m in s.neu]
zeige_alt = alt if len(alt) <= 12 else []
st.plotly_chart(V.build_graph(g, aktuell.x, neu=aktuell.neu, alt=zeige_alt), width="stretch", key=f"graph1_{schluessel}_{schritt}")
if g.m > C.ZEICHNE_ALLE_KANTEN_BIS:
    st.caption(f"Bei mehr als {C.ZEICHNE_ALLE_KANTEN_BIS} Kanten werden nur die Kanten mit x > 0 gezeichnet.")
if len(alt) > 12:
    st.caption(f"{len(alt)} frühere Mengen werden nicht umrandet.")

zustand = "ganzzahlig" if LP.ist_ganzzahlig(aktuell.x) else ("gebrochen, nur Werte 0, ½ und 1" if LP.ist_halbzahlig(aktuell.x) else "gebrochen")
zeilen = [f"**Schritt {schritt}:** LP-Wert {E.zahl(aktuell.wert, 4)}, Lösung {zustand}."]
if aktuell.neu:
    zeilen.append("Neu: " + ", ".join(E.mengen_name(g, m) for m in aktuell.neu[:8]) + (" …" if len(aktuell.neu) > 8 else "") + ".")
    if g.n <= C.FACETTEN_MAX_N:
        facetten = set(_facetten(settings).mengen)
        ohne = [m for m in aktuell.neu if m not in facetten]
        if ohne:
            zeilen.append(f"Davon {len(ohne)} ohne eigene Facette: " + ", ".join(E.mengen_name(g, m) for m in ohne[:4])
                          + (" …" if len(ohne) > 4 else "") + " (bei dieser Ecke verletzt, für die Beschreibung aber nicht nötig).")
        else:
            zeilen.append("Jede davon ist eine eigene Facette.")
if a.optimum is not None and aktuell.wert <= a.optimum + N.WERT_TOL and not LP.ist_ganzzahlig(aktuell.x):
    zeilen.append("Der Wert stimmt schon, die Lösung ist aber noch gebrochen: es gibt auch eine ganzzahlige beste Lösung, der Löser liefert eine andere.")
st.markdown(" ".join(zeilen))
st.plotly_chart(V.build_stufen(a.lauf.schritte, a.optimum, schritt), width="stretch", key=f"stufen_{schluessel}_{schritt}")

if st.button("📄 PDF-Bericht erstellen", key="pdf_knopf"):
    st.session_state["pdf"] = (schluessel, PDF.erzeuge_pdf(a, graph_text, verdikt1))
if st.session_state.get("pdf", (None, None))[0] == schluessel:
    st.download_button("PDF herunterladen", st.session_state["pdf"][1], file_name="matching-polytop.pdf", mime="application/pdf",
                       key="pdf_download")

key_h = E.zeile_zu(settings, "haeufigkeit")
if key_h:
    z = E.tabellen()["haeufigkeit"][key_h]
    spanne = f" Lücke dort im Median {E.prozent(z['luecke_median'], 2)}, größte {E.prozent(z['luecke_max'], 2)}." if z["mit_luecke"] else ""
    st.info(f"**Vorgerechnet** ({C.zeilen_name(z)}): {z['mit_luecke']} von {z['instanzen']} Graphen haben mit nur den Gradschranken eine "
            f"Wertlücke.{spanne}")
else:
    st.caption("Für genau diese Einstellung gibt es keine vorgerechnete Häufigkeit; die Reihen stehen in Experiment 4.")

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 2. Welche ungeraden Mengen braucht die Hülle?")
st.markdown(
    "Nicht jede ungerade Menge ist nötig. Eine eigene **Facette** liefert $x(E[U]) \\le (|U|-1)/2$ genau dann, wenn der von $U$ induzierte Graph "
    "**faktorkritisch** ist (nach Entfernen jedes Knotens gibt es noch ein perfektes Matching) und **2-knotenzusammenhängend** (er bleibt nach Entfernen "
    "jedes Knotens zusammenhängend); Regel nach Pulleyblank und Edmonds. Andere Mengen sind keine Facette oder wiederholen eine Grad- oder Kantenschranke."
)
if g.n > C.FACETTEN_MAX_N:
    st.info(f"Alle ungeraden Mengen werden bis {C.FACETTEN_MAX_N} Knoten geprüft ({E.zahl_gruppiert(AZ.anzahl_ungerader_mengen(C.FACETTEN_MAX_N))} "
            "Mengen). Wählen Sie links einen Graphen mit höchstens 15 Knoten.")
else:
    bild = _facetten(settings)
    c1, c2, c3 = st.columns(3)
    c1.metric("Ungerade Mengen (ab 3 Knoten)", E.zahl_gruppiert(bild.alle))
    c2.metric("davon eigene Facetten", E.zahl_gruppiert(len(bild.mengen)))
    c3.metric("Gradschranken als Facetten", f"{len(bild.gradknoten)} von {g.n}",
              help="Facette ist die Gradschranke bei Grad ≥ 3, bei Grad 2 ohne Dreieck, oder am Ende einer Einzelkante.")
    art, text = E.verdict_facetten(len(bild.mengen), bild.alle)
    getattr(st, art)(text)
    arten = ["Facettenmengen durchblättern", "eigene Menge wählen"] if bild.mengen else ["eigene Menge wählen"]
    art_wahl = st.radio("Menge", arten, horizontal=True, key=f"mengenart_{bool(bild.mengen)}")
    if art_wahl == arten[0] and bild.mengen:
        if len(bild.mengen) >= 2:
            index = st.slider("Facettenmenge Nr.", 1, len(bild.mengen), 1, key=f"facette_{schluessel}") - 1
        else:
            index = 0
        menge = bild.mengen[index]
    else:
        auswahl = st.multiselect("Knoten der Menge U", list(range(g.n)), default=list(range(min(3, g.n))), format_func=lambda v: g.namen[v],
                                 key=f"eigene_{schluessel}")
        menge = frozenset(auswahl)
    if len(menge) >= 2:
        befund = E.pruefe_menge(g, menge)
        st.plotly_chart(V.build_graph(g, a.grad_x, markiert=[menge], height=380), width="stretch",
                        key=f"graph2_{schluessel}_{AZ.maske_aus_menge(menge)}")
        st.caption("Gezeigt ist die Lösung des LP mit nur den Gradschranken (Schritt 0).")
        punkte = [f"**U = {E.mengen_name(g, menge)}**, {len(menge)} Knoten."]
        if not (befund.ungerade and befund.gross_genug):
            punkte.append("Für eine Ungleichung muss U mindestens drei und ungerade viele Knoten haben.")
        else:
            links = sum(w for (u, v), w in zip(g.kanten, a.grad_x) if u in menge and v in menge)
            grenze = (len(menge) - 1) // 2
            punkte.append(f"Bei der Lösung aus Schritt 0 ist x(E[U]) = {E.bruch(links)}, die Grenze {grenze}: "
                          + ("**verletzt**." if links > grenze + N.VERLETZT_TOL else "erfüllt."))
            punkte.append("Faktorkritisch: " + ("ja." if not befund.ohne_matching else
                          "nein (ohne " + ", ".join(g.namen[v] for v in befund.ohne_matching[:6]) + " gibt es kein perfektes Matching des Rests)."))
            if not befund.zusammenhaengend:
                punkte.append("2-zusammenhängend: nein (schon U selbst hängt nicht zusammen).")
            else:
                punkte.append("2-zusammenhängend: " + ("ja." if not befund.trennend else
                              "nein (ohne " + ", ".join(g.namen[v] for v in befund.trennend[:6]) + " zerfällt der Rest)."))
            punkte.append("**Eigene Facette: ja.**" if befund.facette else "**Eigene Facette: nein.**")
        st.markdown(" ".join(punkte))
    else:
        st.caption("Wählen Sie mindestens zwei Knoten.")
with st.expander("Vorgerechnet: Wie groß ist der Anteil der Facettenmengen?"):
    anteile = E.tabellen()["facettenanteil"]
    st.dataframe(
        [{"Graphen (je 60, 15 Knoten)": C.zeilen_name({**z, "gewichte": E.I.EINS}).replace(", Gewichte alle 1", ""),
          "Facettenmengen im Mittel (Anteil an 16.369)": E.prozent(z["anteil_prozent"]),
          "Menge aller 15 Knoten ist Facette": f"{z['v_ist_facette']} von {z['instanzen']}"} for z in anteile.values()],
        width="stretch", hide_index=True)
    fr = E.tabellen()["facettenregel"]
    st.caption(f"Die Regel wurde exakt (ganzzahliger Rangtest) an allen {E.zahl_gruppiert(fr['graphen'])} Graphen mit 2 bis 7 Knoten und mindestens "
               f"einer Kante geprüft ({E.zahl_gruppiert(fr['pruefungen'])} Einzelprüfungen, "
               f"{E.zahl_gruppiert(fr['facettenmengen'])} von {E.zahl_gruppiert(fr['ungerade_mengen'])} ungeraden Mengen erfüllen die Bedingung), "
               "dazu die Vollständigkeit mit Zufallszielen. Für größere Graphen gilt der Satz, nicht diese Prüfung.")

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 3. Falle: Wie viele Ungleichungen braucht man?")
st.markdown("Wie viele Ungleichungen man nachladen muss, ist keine Eigenschaft des Graphen allein: es hängt daran, **welche** verletzte Ungleichung man "
            "jedes Mal wählt. Zwei Zählstände: **bis der Wert stimmt** (dafür muss man das Optimum aus einer anderen Quelle kennen) und **bis die Regel "
            "nichts mehr findet** (das weiß das Verfahren selbst; bei Padberg–Rao ist dann nichts mehr verletzt).")
with st.expander(f"{len(N.REGELN)} Auswahlregeln: wer macht was?", expanded=True):
    st.dataframe(
        [{"Regel": C.REGEL_NAMEN[regel], "Was sie tut": C.REGEL_BESCHREIBUNG[regel], "Beispiel Hantel (Reihenfolge der Mengen)": _hantel_spur(regel)}
         for regel in N.REGELN],
        width="stretch", hide_index=True)
    st.caption("Die Spuren rechnet der Kern gerade live; bei mehreren besten LP-Lösungen hängt ihre Reihenfolge an der Ecke, die der Löser liefert.")
verfuegbar = E.regeln_fuer(g)
klein = g.n <= C.AUFZAEHL_MAX_N
regel = st.selectbox("Auswahlregel", verfuegbar, format_func=C.REGEL_NAMEN.get, key=f"regel_{'klein' if klein else 'gross'}")
st.caption(C.REGEL_BESCHREIBUNG[regel] + ("" if klein else f" Die Aufzählregeln gibt es nur bis {C.AUFZAEHL_MAX_N} Knoten."))
stand = st.radio("Zählstand", list(C.ZAEHLSTAND_NAMEN), format_func=C.ZAEHLSTAND_NAMEN.get, horizontal=True, key="zaehlstand_radio")
lauf = _regel(settings, regel)
art, text = E.verdict_regel_instanz(C.REGEL_NAMEN[regel], E.zaehle(lauf, a.optimum, stand), lauf.status, stand, a.optimum is not None)
getattr(st, art)(text)
rest = N.noch_verletzt(g.n, g.kanten, lauf.x) if lauf.status == "fertig" else None
if rest is not None:
    st.caption(f"Diese Regel ist am Ende, obwohl noch eine Ungleichung um {E.zahl(rest[0], 3)} verletzt ist: {E.mengen_name(g, rest[1])}.")
if st.toggle("Alle Regeln auf diesem Graphen vergleichen (je Regel höchstens etwa 3 Sekunden)", key="alle_regeln"):
    tabelle = []
    for r_name in verfuegbar:
        l_r = _regel(settings, r_name)
        fertig = l_r.status == "fertig"
        bis = l_r.bis_zum_wert(a.optimum)
        offen = N.noch_verletzt(g.n, g.kanten, l_r.x) if fertig else None
        tabelle.append({"Regel": C.REGEL_NAMEN[r_name],
                        "Ungleichungen bis der Wert stimmt": str(bis[1]) if bis else ("nicht bestimmt" if not fertig or a.optimum is None else "nie"),
                        "bis die Regel nichts mehr findet": str(l_r.anzahl) if fertig else "nicht bestimmt",
                        "Runden": str(l_r.runden) if fertig else f"> {l_r.runden}",
                        "am Ende noch etwas verletzt": "–" if not fertig else ("ja" if offen else "nein")})
    st.dataframe(tabelle, width="stretch", hide_index=True)

st.markdown("**Vorgerechnet: dieselben 100 Graphen, jede Regel** (nur Graphen mit Wertlücke)")
regeln_tab = E.tabellen()["regeln"]
passend = E.zeile_zu(settings, "regeln")
zeile_key = st.selectbox("Instanzfamilie der vorgerechneten Reihe", list(regeln_tab), index=list(regeln_tab).index(passend or "gnp15-0.4-eins"),
                         format_func=lambda k: C.zeilen_name(regeln_tab[k]), key=f"regelzeile_{passend}")
zr = regeln_tab[zeile_key]
mediane = {s: zr["spalten"][s][stand]["median"] for s in zr["spalten"]}
art, text = E.verdict_regeln(mediane, zr["mit_luecke"], stand, C.zeilen_name(zr))
getattr(st, art)(text)
spalten = list(zr["spalten"])
st.plotly_chart(V.build_regelverteilung(zr, stand, spalten, C.SPALTEN_NAMEN), width="stretch", key=f"verteilung_{zeile_key}_{stand}")
st.dataframe([{"Regel": C.SPALTEN_NAMEN[s], "Median": E.zahl(zr["spalten"][s][stand]["median"], 1),
               "größte": str(zr["spalten"][s][stand]["max"])} for s in spalten], width="stretch", hide_index=True)
st.caption("„Kleinste, nur Facettenmengen“ wählt wie „kleinste“, aber nur unter den Mengen aus Experiment 2. Von den mit „kleinste“ gewählten Mengen "
           f"waren in dieser Reihe {zr['spalten']['kleinste']['keine_facettenmenge']} von {zr['spalten']['kleinste']['gewaehlt']} keine "
           f"Facettenmengen, bei „Zufall“ {zr['spalten']['zufall']['keine_facettenmenge']} von {zr['spalten']['zufall']['gewaehlt']}.")

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 4. Ist es nur die Parität?")
st.markdown("Bei ungeradem n ist die Menge **aller** Knoten selbst eine ungerade Menge: ein Matching hat höchstens (n − 1)/2 Kanten, das LP mit nur den "
            "Gradschranken kann n/2 erreichen. Schließt diese eine Ungleichung schon die ganze Wertlücke? Das hängt an der Instanzfamilie.")
haeuf = E.tabellen()["haeufigkeit"]
passend_h = E.zeile_zu(settings, "haeufigkeit")
key4 = st.selectbox("Vorgerechnete Reihe (je 300 Graphen)", list(haeuf), index=list(haeuf).index(passend_h or "gnp15-0.4-eins"),
                    format_func=lambda k: C.zeilen_name(haeuf[k]), key=f"paritaetzeile_{passend_h}")
z4 = haeuf[key4]
d1, d2, d3 = st.columns(3)
d1.metric("Graphen mit Wertlücke", f"{z4['mit_luecke']} von {z4['instanzen']}")
d2.metric("Lücke (Median der Graphen mit Lücke)", E.prozent(z4["luecke_median"], 2) if z4["luecke_median"] is not None else "–")
d3.metric("Menge aller Knoten schließt die Lücke", f"{z4['v_schliesst']} von {z4['v_geprueft']}" if z4["v_geprueft"] else "–")
art, text = E.verdict_paritaet(z4, C.zeilen_name(z4))
getattr(st, art)(text)
art, text = E.verdict_v_allein(a.grad_wert, E.v_allein(g, a.optimum), a.optimum)
getattr(st, art)(text)
with st.expander("Alle vorgerechneten Reihen"):
    st.dataframe(
        [{"Reihe": C.zeilen_name(z), "mit Wertlücke": f"{z['mit_luecke']}/{z['instanzen']}",
          "Lücke Median": E.prozent(z["luecke_median"], 2) if z["luecke_median"] is not None else "–",
          "größte": E.prozent(z["luecke_max"], 2) if z["luecke_max"] is not None else "–",
          "alle Knoten genügen": f"{z['v_schliesst']}/{z['v_geprueft']}" if z["v_geprueft"] else "– (n gerade)",
          "Komponentenregel erreicht den Wert": f"{z['komp_wert_mit_luecke']}/{z['mit_luecke']}"} for z in haeuf.values()],
        width="stretch", hide_index=True)
    st.caption("Lösungen mit nur den Gradschranken: in allen Reihen nur Werte 0, ½ und 1 (jede Ecke dieses LP ist halbzahlig; ein Löser, der keine Ecke liefert, kann andere Werte zeigen). "
               "„Komponentenregel erreicht den Wert“: alle je Runde.")

st.markdown("---")

# --- Experiment 5 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 5. Trennen ohne Aufzählen")
st.markdown(
    "**Padberg–Rao:** Man hängt einen Zusatzknoten z an: die Kante (v, z) bekommt die Kapazität $1 - x(\\delta(v))$, jede Kante des Graphen die "
    "Kapazität $x_e$. Für ungerades U gilt dann $x(E[U]) - (|U|-1)/2 = (1 - \\text{Kapazität des Schnitts um } U)/2$. Gesucht ist also ein Schnitt "
    "unter 1, der ungerade viele Knoten abtrennt. Es genügt, die Schnitte eines **Gomory-Hu-Baums** anzusehen (ein Baum, der für jedes Knotenpaar "
    "einen kleinsten Schnitt enthält; mehr dazu in der [Gomory-Hu-Demo](https://github.com/sebastian-hanisch/gomory-hu-demo)). Die "
    "**Komponentenregel** prüft nur die ungeraden Zusammenhangskomponenten der gebrochenen Kanten; findet sie nichts, kann trotzdem etwas verletzt sein."
)
verfahren = st.selectbox("Verfahren", (N.PR_ALLE, N.PR_EINE, N.KOMP_ALLE, N.KOMP_EINE), format_func=C.REGEL_NAMEN.get, key="verfahren_select")
st.caption(C.REGEL_BESCHREIBUNG[verfahren])
komp_dabei = g.m <= C.KOMP_AUTOMATISCH_BIS_KANTEN or verfahren in (N.KOMP_ALLE, N.KOMP_EINE)
if not komp_dabei:
    komp_dabei = st.toggle(f"Komponentenregel auf diesem großen Graphen mitrechnen (mehr als {C.KOMP_AUTOMATISCH_BIS_KANTEN} Kanten, bis etwa 3 Sekunden)",
                           key="komp_mitrechnen")
lv = _regel(settings, verfahren)
e1, e2, e3, e4 = st.columns(4)
e1.metric("Ungleichungen", lv.anzahl if lv.status == "fertig" else f"> {lv.anzahl}")
e2.metric("Runden", lv.runden if lv.status == "fertig" else f"> {lv.runden}")
e3.metric("Geprüfte Kandidaten (Baumschnitte bzw. Komponenten)", E.zahl_gruppiert(lv.geprueft))
alle_mengen = AZ.anzahl_ungerader_mengen(g.n)
e4.metric("Alle ungeraden Mengen", E.zahl_gruppiert(alle_mengen) if alle_mengen < 10**9 else f"{alle_mengen:.2e}".replace(".", ",").replace("e+", "·10^"))
if lv.status != "fertig":
    st.warning("Dieser Lauf ist an der Runden- oder Zeitgrenze abgebrochen: die Zahlen sind untere Grenzen, das Ende ist nicht bestimmt.")
if komp_dabei:
    komp = _regel(settings, N.KOMP_ALLE)
    komp_rest = N.noch_verletzt(g.n, g.kanten, komp.x) if komp.status == "fertig" else None
    komp_stimmt = None if a.optimum is None else bool(komp.wert <= a.optimum + N.WERT_TOL)
    art, text = E.verdict_trennen(a.lauf.anzahl, a.lauf.status, komp.anzahl, komp.status, komp.runden,
                                  None if komp_rest is None else komp_rest[0], komp_stimmt)
    getattr(st, art)(text)
    st.caption("Das Verdikt vergleicht immer Padberg–Rao und Komponentenregel, beide mit „alle je Runde“, auf diesem Graphen.")
st.button("Beispiel laden: ein Zufallsgraph, auf dem die Komponentenregel in einem Probelauf stehen blieb", on_click=P.apply_einstellungen,
          args=(C.BEISPIEL_HAENGT,), key="beispiel_haengt")

if g.n <= C.HILFSGRAPH_MAX_N:
    st.markdown("**Der Hilfsgraph und sein Gomory-Hu-Baum** (Padberg–Rao, alle je Runde)")
    if a.lauf.runden >= 1:
        schritt5 = st.slider("Zustand vor der Trennung in Runde", 1, a.lauf.runden + 1, 1, key=f"schritt5_{schluessel}") - 1
    else:
        schritt5 = 0
    x5 = a.lauf.schritte[schritt5].x
    anzahl_h, kap, markiert = N.hilfsgraph_matching(g.n, g.kanten, x5)
    gefunden, _ = N.padberg_rao(g.n, g.kanten, x5)
    anzahl_k, kapazitaet, gruppen = T.zusammenziehen(anzahl_h, kap)
    eltern, gewichte_baum, _ = T.gomory_hu(anzahl_k, kapazitaet)
    marke, seite = None, None
    if gefunden:
        seite = gefunden[0][1]
        for kind, teil in T.teilbaeume(eltern).items():
            alte = frozenset(v for t in teil for v in gruppen[t])
            if alte == seite or alte == frozenset(range(anzahl_h)) - seite:
                marke = kind
                break
    links, rechts = st.columns(2)
    with links:
        st.plotly_chart(V.build_hilfsgraph(g, kap, seite), width="stretch", key=f"hilfsgraph_{schluessel}_{schritt5}")
    with rechts:
        st.plotly_chart(V.build_baum(g, gruppen, eltern, gewichte_baum, marke), width="stretch", key=f"baum_{schluessel}_{schritt5}")
    if gefunden:
        st.markdown(f"Der stärkste verletzte ungerade Baumschnitt trennt **{E.mengen_name(g, seite)}** ab: Schnittwert "
                    f"{E.bruch(1 - 2 * gefunden[0][0])} < 1, also ist die Ungleichung um {E.bruch(gefunden[0][0])} verletzt. "
                    f"In dieser Runde liefert der Baum {len(gefunden)} verletzte {'Menge' if len(gefunden) == 1 else 'Mengen'}.")
    else:
        st.markdown("Kein ungerader Baumschnitt liegt unter 1: es ist keine ungerade Menge mehr verletzt.")
    st.caption("Knoten, die durch Kanten mit Kapazität ≥ 1 verbunden sind, werden vorher zusammengezogen (Baumknoten mit mehreren Namen). "
               "z ist markiert, wenn n ungerade ist.")
else:
    st.caption(f"Hilfsgraph und Baum werden bis {C.HILFSGRAPH_MAX_N} Knoten gezeichnet (etwa mit der Hantel oder den fünf Knoten links).")

gross = E.tabellen()["gross"]
zg = gross["gnp80-90-110"]
st.info(f"**Vorgerechnet** (G(80; 4/79), Gewichte 90 bis 110, {zg['mit_luecke']} von {zg['instanzen']} Graphen mit Wertlücke, beide alle je Runde, "
        f"bis das Verfahren nichts mehr findet): Padberg–Rao im Median {E.zahl(zg['pr']['median'], 1)} Ungleichungen (größte {zg['pr']['max']}), "
        f"Komponentenregel {E.zahl(zg['komp']['median'], 1)} (größte {zg['komp']['max']}). Die Komponentenregel erreicht den richtigen Wert auf "
        f"{zg['komp']['erreicht_wert']} von {zg['mit_luecke']}.")
with st.expander("Alle großen Reihen (mittlerer Grad 4)"):
    st.dataframe(
        [{"Reihe": f"G({z['n']}; 4/{z['n'] - 1}), Gewichte {C.GEWICHTE_NAMEN[z['gewichte']]}", "mit Wertlücke": z["mit_luecke"],
          "Padberg–Rao Median / größte": f"{E.zahl(z['pr']['median'], 1)} / {z['pr']['max']}",
          "Komponentenregel Median / größte": f"{E.zahl(z['komp']['median'], 1)} / {z['komp']['max']}",
          "Komponentenregel erreicht den Wert": f"{z['komp']['erreicht_wert']} von {z['mit_luecke']}"} for z in gross.values()],
        width="stretch", hide_index=True)

st.markdown("---")

# --- Experiment 6 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 6. Die duale Seite")
reiter_tdi, reiter_bluete = st.tabs(["Totale duale Ganzzahligkeit (TDI)", "Blütenpreise"])
with reiter_tdi:
    st.markdown(
        "Ein System $Ax \\le b$ ist **total dual ganzzahlig (TDI)**, wenn für **jedes** ganzzahlige Zielgewicht, bei dem das Maximum endlich ist, das "
        "duale LP eine **ganzzahlige** beste Lösung hat. Das ist eine Eigenschaft des **Systems**, nicht der Punktmenge. Beim Matching ist das System aus "
        "Gradschranken und allen $x(E[U])$ TDI (Cunningham und Marsh), nach der Literatur auch das Teilsystem aus den Facettenzeilen (für diesen zweiten Teil ist hier keine Quelle eingesehen). Beim **perfekten** Matching in "
        "**Schnittform** ($x(\\delta(v)) = 1$, $x(\\delta(U)) \\ge 1$) gilt das nicht."
    )
    st.markdown("**K4, alle Zielgewichte 1** (Dual mit dem Löser, live)")
    zeilen_k4 = []
    for system in D.SYSTEME:
        fall = _tdi(4, system, (1,) * 6)
        zeilen_k4.append({"System": E.SYSTEM_NAMEN[system], "bestes Matching": E.zahl(fall.bestes), "LP-Dualwert": E.zahl(fall.lp_wert),
                          "bestes ganzzahliges Dual": E.zahl(fall.ganz_wert) if fall.ganz_wert is not None else "nicht bestimmt"})
    st.dataframe(zeilen_k4, width="stretch", hide_index=True)
    art, text = E.verdict_tdi_einzelfall(_tdi(4, "schnitt", (1,) * 6), "schnitt")
    getattr(st, art)(text)
    (ohne_lp, ohne_ganz), (mit_lp, mit_ganz) = _zwei_zeilen()
    st.markdown("**Zwei Zeilen, dieselbe Punktmenge:** {x₁ + x₂ ≤ 0, x₁ − x₂ ≤ 0} mit Zielgewicht (1, 0). Ohne weitere Zeile ist die einzige duale Lösung "
                f"y = ({E.bruch(ohne_lp[0])}, {E.bruch(ohne_lp[1])}), eine ganzzahlige gibt es "
                f"{'nicht' if ohne_ganz is None else ('nach nicht beendeter Rechnung unbekannt' if ohne_ganz == D.OFFEN else 'doch')}. Mit der überflüssigen Zeile x₁ ≤ 0 gibt es die ganzzahlige Lösung "
                f"y = ({', '.join(E.zahl(v) for v in mit_ganz) if isinstance(mit_ganz, tuple) else 'nicht bestimmt'}).")
    st.markdown("**Zufällige Zielgewichte**")
    f1, f2, f3, f4 = st.columns(4)
    graph_tdi = f1.selectbox("Graph", ("K4", "K6"), key="tdi_graph")
    system_tdi = f2.selectbox("System", D.SYSTEME, index=3, format_func=E.SYSTEM_NAMEN.get, key="tdi_system")
    gew_tdi = f3.selectbox("Zielgewichte", ("0..3", "0..20"), index=1, format_func=E.TDI_GEWICHTE_NAMEN.get, key="tdi_gewichte")
    seed_tdi = f4.number_input("Zufalls-Seed der Zielgewichte", 0, C.SEED_MAX, 1, step=1, key="tdi_seed")
    n_tdi = int(graph_tdi[1])
    lo, hi = (0, 3) if gew_tdi == "0..3" else (0, 20)
    w_tdi = D.ziehe_zielgewichte(SplitMix64(int(seed_tdi)), n_tdi * (n_tdi - 1) // 2, lo, hi)
    st.caption(f"Zielgewichte der Kanten (in der Reihenfolge der Paare): {', '.join(str(v) for v in w_tdi)}")
    art, text = E.verdict_tdi_einzelfall(_tdi(n_tdi, system_tdi, tuple(w_tdi)), system_tdi)
    getattr(st, art)(text)
    zt = E.tdi_zeile(graph_tdi, system_tdi, gew_tdi)
    art, text = E.verdict_tdi(zt)
    getattr(st, art)("**Vorgerechnet:** " + text)
    with st.expander("Alle vorgerechneten TDI-Reihen"):
        st.dataframe(
            [{"Graph": E.TDI_GRAPH_NAMEN[z["graph"]], "System": E.SYSTEM_NAMEN[z["system"]], "Zielgewichte": E.TDI_GEWICHTE_NAMEN[z["gewichte"]],
              "Versuche": z["versuche"], "ganzzahliges Dual mit gleichem Wert": z["ganzzahlig_gleich_gut"],
              "LP-Dual des Lösers gebrochen": z["lp_dual_gebrochen"]} for z in E.tabellen()["tdi"]],
            width="stretch", hide_index=True)
        st.caption("Dass das LP-Dual des Lösers gebrochen ist, sagt nichts über TDI: oft gibt es trotzdem ein ganzzahliges Dualoptimum.")

with reiter_bluete:
    st.markdown(
        "Das gewichtete Blossom-Verfahren der Demo [Weighted Blossom](https://github.com/sebastian-hanisch/weighted-blossom-demo) sucht erst die größte "
        "Zahl k von Paaren, dann die kleinsten Kosten, und führt dabei **Blütenpreise** $z_B$ für ungerade Mengen. Teilt man seine (verdoppelten) "
        "Knotenpreise durch 2, zieht den kleinsten davon (δ) ab und setzt 2δ als Preis der Gleichung x(E) = k, so entsteht eine duale Lösung des LP "
        "**größtes Gewicht (größte Kosten + 1 − Kosten) mit Gradschranken, allen ungeraden Mengen und x(E) = k**. Diese Demo rechnet keinen "
        "Blossom-Lauf; die Preise der Beispielkarte sind vorgerechnet und werden hier live geprüft."
    )
    bg, bb = E.bluetenbeispiel()
    paare = {tuple(sorted(p)) for p in bb["paare"]}
    x_paare = [1.0 if e in paare else 0.0 for e in bg.kanten]
    mengen_z = [frozenset(s) for s, _ in bb["z"]]
    st.plotly_chart(V.build_graph(bg, x_paare, neu=mengen_z, height=420), width="stretch", key="bluete_karte")
    st.caption(f"Vorgerechnete Karte mit {bg.n} Punkten (Reichweite {bb['reichweite']}, Zufalls-Seed {bb['seed']}); Kantengewicht = größte Kosten + 1 "
               f"− Kosten (Kosten: aufgerundeter Abstand). Grün: die {bb['k']} gewählten Paare; violett: die Mengen mit Preis z > 0.")
    st.dataframe([{"Menge U": E.mengen_name(bg, s), "Preis z": int(w)} for s, w in bb["z"]], width="stretch", hide_index=True)
    art, text = E.verdict_bluete(_bluete())
    getattr(st, art)(text)
    su = E.tabellen()["bluete"]["summe"]
    st.info(f"**Vorgerechnet** ({su['karten']} Karten mit 8 bis 14 Punkten, Reichweite 30, 40 oder 50): die Blütenpreise sind auf "
            f"{su['optimales_dual']} von {su['karten']} ein optimales Dual; HiGHS liefert dieselben Mengenpreise nur auf "
            f"{su['gleiche_preise_wie_loeser']}. {su['karten_mit_mengenpreis']} Karten haben mindestens eine Menge mit Preis; von zusammen "
            f"{su['mengen_mit_preis']} solchen Mengen sind {su['keine_facettenmenge']} keine Facettenmenge.")

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie fehlt | Wer setzt an |
|---|---|---|
| **Der Graph ist beliebig** (nicht bipartit) | Bei bipartiten Graphen ist die Inzidenzmatrix total unimodular, die Gradschranken genügen; keine ungerade Menge ist dann eine Facette. | [Totale Unimodularität](https://github.com/sebastian-hanisch/totale-unimodularitaet-demo) |
| **Jeder Knoten höchstens ein Partner** | Hat jeder Knoten genau zwei und hängt alles zusammen (Rundreise), reichen die hier gezeigten Ungleichungen nicht; dort kommen u. a. Subtour- und 2-Matching-Ungleichungen dazu, die zusammen immer noch nicht genügen. | [Rundreise-Polytop](https://github.com/sebastian-hanisch/rundreise-polytop-demo) |
| **Eine Familie genügt** | Das ist beim Matching so. Bei stabilen Mengen (ein Matching ist eine stabile Menge im Kantengraphen) reichen die bekannten Familien im Allgemeinen nicht. | [Stabile Mengen](https://github.com/sebastian-hanisch/stabile-mengen-polytop-demo) |
| **Man kennt die Familie schon** | Aus den Gradschranken entstehen die Ungleichungen der ungeraden Mengen durch Addieren, Halbieren und Abrunden (eine Runde Chvátal-Gomory). | [Chvátal-Gomory](https://github.com/sebastian-hanisch/chvatal-gomory-demo) |
| **Polynomielles Trennen heißt kleines LP** | Nein: trennbar heißt nicht, dass das LP mit allen Ungleichungen klein ist. Die Beschreibung kann exponentiell viele Zeilen brauchen. | Reiter zu erweiterten Formulierungen in der [Rundreise-Demo](https://github.com/sebastian-hanisch/rundreise-polytop-demo) |
| **Selbst gewählte Zufallsfamilien** | Alle Häufigkeiten gelten für die genannten Zufallsgraphen und Karten, nicht für „Graphen im Allgemeinen“. Zahlen nachgeladener Ungleichungen hängen an der Auswahlregel und an der Ecke, die der Löser liefert. | – |
| **Nachladen statt Kombinatorik** | Die Verfahren [Blossom](https://github.com/sebastian-hanisch/blossom-demo) und [Weighted Blossom](https://github.com/sebastian-hanisch/weighted-blossom-demo) lösen dasselbe Problem ohne LP; Laufzeiten werden hier nicht verglichen. Edmonds' Satz wird nicht bewiesen. | – |

Verwandt: [LP-Dualität](https://github.com/sebastian-hanisch/lp-dualitaet-demo), [Simplex im Tableau](https://github.com/sebastian-hanisch/tableau-simplex-demo), [Matroid-Polytop](https://github.com/sebastian-hanisch/matroid-polytop-demo) (dort ist die Beschreibung vollständig bekannt und ein Greedy-Verfahren genügt).
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: ein Graph mit Knotenmenge $V$, Kantenmenge $E$ und ganzzahligen Gewichten $w_e \ge 1$. Gesucht: ein Matching mit größtem Gewicht.

| Symbol | Bedeutung |
|---|---|
| $x_e$ | Wert der Kante $e$ (1 = gewählt) |
| $\delta(v)$ | Kanten am Knoten $v$ |
| $E[U]$ | Kanten mit beiden Enden in der Knotenmenge $U$ |
| $x(F)$ | Summe der $x_e$ über die Kantenmenge $F$ |
| $y_v$, $z_U$ | Dualvariablen der Gradschranke an $v$ und der Menge $U$ |
| $z$ (Knoten) | Zusatzknoten des Hilfsgraphen $H$ |

**LP-Relaxierung (nur Gradschranken).**

$$\max \sum_{e \in E} w_e x_e$$

$$x(\delta(v)) \le 1 \quad \text{für jeden Knoten } v \in V$$

$$x_e \ge 0 \quad \text{für jede Kante } e \in E$$

**Ungleichungen der ungeraden Mengen.**

$$x(E[U]) \le \frac{|U| - 1}{2} \quad \text{für jedes } U \subseteq V \text{ mit } |U| \ge 3 \text{ ungerade}$$

**Satz (Edmonds).** Für jeden Graphen beschreiben $x_e \ge 0$, die Gradschranken und alle diese Ungleichungen die konvexe Hülle aller Matching-Vektoren.

**Facetten (Regel nach Pulleyblank und Edmonds).** Nötig sind: $x_e \ge 0$; die Gradschranken an Knoten mit Grad $\ge 3$, mit Grad 2 ohne Dreieck oder mit Grad 1 neben einem Nachbarn mit Grad 1; und $x(E[U])$ für faktorkritische, 2-knotenzusammenhängende $U$. Das System aus diesen Zeilen ist vollständig; jede weggelassene Ungleichung ist eine nichtnegative ganzzahlige Kombination.

**Trennen nach Padberg und Rao.** Im Hilfsgraphen $H$ hat die Kante $e$ die Kapazität $x_e$ und die Kante $(v, z)$ die Kapazität $s_v = 1 - x(\delta(v))$. Der Schnitt um $U \subseteq V$ hat die Kapazität $c(\delta_H(U)) = x(\delta(U)) + \sum_{v \in U} s_v$. Mit $\sum_{v \in U} x(\delta(v)) = 2 x(E[U]) + x(\delta(U))$ folgt

$$x(E[U]) - \frac{|U| - 1}{2} = \frac{1 - c(\delta_H(U))}{2}$$

Verletzt ist die Ungleichung also genau dann, wenn $c(\delta_H(U)) < 1$. Markiert sind alle Knoten aus $V$ und, bei ungeradem $|V|$, auch $z$; gesucht ist ein Schnitt mit ungerade vielen markierten Knoten. Unter den Schnitten eines Gomory-Hu-Baums liegt ein kleinster solcher Schnitt.

**Warum der Baum über alle Knoten genügt** (eigene Herleitung, nicht extern geprüft, in den Tests gegen das Aufzählen aller Schnitte geprüft): Sei $S$ ein kleinster ungerader Schnitt. Die Seiten der Baumkanten, die $S$ trennt, haben zusammen dieselbe Parität markierter Knoten wie $S$, also trennt eine dieser Baumkanten ungerade viele ab. Ihr Schnitt ist ein kleinster Schnitt zwischen ihren Enden, die auf verschiedenen Seiten von $S$ liegen, also höchstens so groß wie $S$. Kanten mit Kapazität $\ge 1$ liegen in keinem Schnitt unter 1 und werden vorher zusammengezogen.

**Warum das Nachladen mit exakter Trennung ganzzahlig endet.** Ist nichts mehr verletzt, erfüllt die Ecke $x$ des LP alle Ungleichungen aus dem Satz und liegt im Matching-Polytop. Das Polytop liegt im LP-Bereich; eine Ecke des größeren Bereichs, die im kleineren liegt, ist auch dort eine Ecke, also ein Matching.

**Duales LP.**

$$\min \sum_{v \in V} y_v + \sum_{U} \frac{|U| - 1}{2} z_U$$

$$y_a + y_b + \sum_{U \,:\, a, b \in U} z_U \ge w_{ab} \quad \text{für jede Kante } ab \in E$$

$$y \ge 0, \quad z \ge 0$$

Mit $x(E[U])$ gibt es für ganzzahlige Gewichte immer eine ganzzahlige beste duale Lösung (Cunningham und Marsh).

**Lücke.** (LP-Wert − Optimum) / Optimum, in der Anzeige in $\%$ des Optimums.

**Rechenweg der Demo.** HiGHS, dualer Simplex; verletzt heißt Verletzung über $10^{-6}$; „der Wert stimmt“ heißt LP-Wert höchstens Optimum $+\, 10^{-5}$. Die Maximalflüsse rechnet `scipy.sparse.csgraph.maximum_flow` mit auf $10^{-7}$ gerundeten Kapazitäten; die Schnittwerte werden danach neu berechnet. Das Optimum ist bewiesen, wenn das Nachladen ganzzahlig endet (die Lösung erreicht dann die Schranke der Relaxierung); bis 15 Knoten prüft zusätzlich ein ganzzahliges Programm ohne die Ungleichungen.

**Literatur** (Sätze mit den genannten Voraussetzungen aus Skripten; die Originalarbeiten sind nicht gelesen): A. Schrijver, *A Course in Combinatorial Optimization* (offenes Vorlesungsskript), Korollar 5.6b (Matching-Polytop, nach Edmonds) und Satz 5.7 (Cunningham und Marsh). Facettenregel nach Pulleyblank und Edmonds (1974), hier nach einem Lehrbuchauszug „The matching polytope“, Satz 25.4. Padberg und Rao (1982), hier nach A. Letchford, G. Reinelt, D. O. Theis, SIAM J. Discrete Math. 22 (2008), die den Satz mit einem Gomory-Hu-Baum zu einer Terminalmenge darstellen. Der Gomory-Hu-Baum folgt der Bauart nach Gusfield.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Fehlende Ungleichungen: von Ecken bis Runden](https://sebastianhanisch.net/konzepte-polyeder.html)."
)
