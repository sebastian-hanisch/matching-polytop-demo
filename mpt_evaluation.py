"""Auswertung und Verdikte. Jedes Verdikt ist eine reine Funktion aus gerechneten Werten zu (Art, Text); die App ruft getattr(st, Art)(Text)."""

import json
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import mpt_aufzaehlen as AZ
import mpt_constants as C
import mpt_dual as D
import mpt_facetten as FA
import mpt_instanzen as I
import mpt_lp as LP
import mpt_nachladen as N
import mpt_referenz as R
from mpt_rng import SplitMix64

TABELLEN_DATEI = Path(__file__).resolve().parent / "mpt_tabellen.json"
ZUFALLSWAHL_BASIS = 425000       # Strom der Zufallswahl: Basis + Instanz-Seed (wie in den Messreihen)


@lru_cache(maxsize=1)
def tabellen() -> dict:
    return json.loads(TABELLEN_DATEI.read_text(encoding="utf-8"))


# --- Schreibweisen --------------------------------------------------------------------------------------------------------------------------

def zahl(wert, stellen: int = 2) -> str:
    """Deutsche Schreibweise: ganze Zahlen ohne Nachkommastellen, sonst höchstens `stellen`, mit Komma."""
    if wert is None:
        return "–"
    if abs(wert - round(wert)) < 1e-9:
        return str(int(round(wert)))
    return f"{wert:.{stellen}f}".rstrip("0").rstrip(".").replace(".", ",")


def prozent(wert, stellen: int = 1) -> str:
    return f"{wert:.{stellen}f}".replace(".", ",") + " %"


def bruch(wert, nenner_max: int = 12) -> str:
    """Ein LP-Wert als Bruch, wenn er (bis auf Rundung) einer mit kleinem Nenner ist, sonst mit zwei Nachkommastellen."""
    f = Fraction(float(wert)).limit_denominator(nenner_max)
    if abs(float(f) - wert) < 1e-7:
        if f.denominator == 1:
            return str(f.numerator)
        return {Fraction(1, 2): "½", Fraction(1, 3): "⅓", Fraction(2, 3): "⅔", Fraction(1, 4): "¼", Fraction(3, 4): "¾"}.get(
            f, f"{f.numerator}/{f.denominator}")
    return zahl(wert)


def ungleichungen(k) -> str:
    """„1 Ungleichung“, „3 Ungleichungen“."""
    return f"{k} {'Ungleichung' if k == 1 else 'Ungleichungen'}"


def mengen_name(g: I.Graph, menge) -> str:
    namen = [g.namen[v] for v in sorted(menge)]
    return "{" + ", ".join(namen) + "}"


# --- Einstellungen und Instanz -----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    familie: str = "hantel"
    n: int = C.DEFAULT_N
    p: int = C.DEFAULT_P
    r: int = C.DEFAULT_R
    gw: str = I.EINS
    kw: str = I.NAEHE
    seed: int = C.DEFAULT_SEED

    def bereinigt(self) -> "Settings":
        """Nicht benutzte Felder auf den Standard setzen: so hängt der Zwischenspeicher nur an dem, was die Instanz bestimmt."""
        standard = Settings(familie=self.familie)
        if self.familie == "gnp":
            return replace(standard, n=self.n, p=self.p, gw=self.gw, seed=self.seed)
        if self.familie == "karte":
            return replace(standard, n=self.n, r=self.r, kw=self.kw, seed=self.seed)
        return standard


def instanz_von(s: Settings) -> I.Graph:
    if s.familie == "gnp":
        return I.gnp(s.seed, s.n, s.p / 100, s.gw)
    if s.familie == "karte":
        return I.karte(s.seed, s.n, s.r, s.kw)
    return I.FESTE[s.familie]()


@dataclass(frozen=True)
class Analyse:
    graph: I.Graph
    lauf: N.Lauf            # Padberg–Rao, alle je Runde
    optimum: object         # ganze Zahl oder None (nicht bestimmt)
    quelle: str             # "zertifikat" | "milp" | "-"
    auswahl: tuple          # Kantennummern eines besten Matchings (oder leer)
    fehler: tuple           # Verstöße der unabhängigen Prüfung (sollte leer sein)

    @property
    def grad_wert(self) -> float:
        return self.lauf.schritte[0].wert

    @property
    def grad_x(self) -> tuple:
        return self.lauf.schritte[0].x

    @property
    def luecke(self):
        """(LP-Wert - Optimum) / Optimum in Prozent mit nur den Gradschranken, oder None."""
        if self.optimum is None or self.optimum <= 0:
            return None
        return max(0.0, 100.0 * (self.grad_wert - self.optimum) / self.optimum)


def analyse(s: Settings) -> Analyse:
    """Instanz, Padberg–Rao-Lauf und Optimum. Das Optimum ist bewiesen, wenn der Lauf ganzzahlig endet (die Lösung ist dann ein Matching, dessen
    Gewicht die Schranke der Relaxierung erreicht); bis 15 Knoten prüft zusätzlich ein ganzzahliges Programm ohne die Ungleichungen dagegen."""
    g = instanz_von(s)
    lauf = N.lauf(g.n, g.kanten, g.gewichte, N.PR_ALLE, max_runden=C.HAUPT_MAX_RUNDEN, zeitbudget=C.HAUPT_ZEITBUDGET)
    fehler, optimum, quelle, auswahl = [], None, "-", ()
    if any(len(m) % 2 == 0 or len(m) < 3 for m in lauf.mengen):
        fehler.append("eine nachgeladene Menge ist nicht ungerade")
    kandidat = R.auswahl_aus_loesung(g.n, g.kanten, lauf.x) if lauf.status == "fertig" else None
    if kandidat is not None:
        gewicht = sum(g.gewichte[j] for j in kandidat)
        if abs(gewicht - lauf.wert) <= N.WERT_TOL:
            optimum, quelle, auswahl = int(gewicht), "zertifikat", kandidat
    if optimum is None or g.n <= C.AUFZAEHL_MAX_N:
        wert, aus = R.optimum_milp(g.n, g.kanten, g.gewichte)
        if wert is not None:
            if optimum is None:
                optimum, quelle, auswahl = wert, "milp", aus
            elif wert != optimum:
                fehler.append(f"Zertifikat ({optimum}) und ganzzahliges Programm ({wert}) widersprechen sich")
    if optimum is not None and lauf.wert < optimum - N.WERT_TOL:
        fehler.append("das LP mit den nachgeladenen Ungleichungen liegt unter dem Optimum")
    return Analyse(g, lauf, optimum, quelle, auswahl, tuple(fehler))


def regel_lauf(g: I.Graph, regel: str, seed: int) -> N.Lauf:
    """Ein Lauf nach der Auswahlregel mit den Rechengrenzen der App. Aufzählregeln nur bis AUFZAEHL_MAX_N Knoten."""
    if regel in N.AUFZAEHL_REGELN and g.n > C.AUFZAEHL_MAX_N:
        raise ValueError(f"Aufzählen nur bis {C.AUFZAEHL_MAX_N} Knoten")
    klein = g.n <= C.AUFZAEHL_MAX_N
    return N.lauf(g.n, g.kanten, g.gewichte, regel, rng=SplitMix64(ZUFALLSWAHL_BASIS + seed),
                  max_runden=C.KLEIN_MAX_RUNDEN if klein else C.GROSS_MAX_RUNDEN,
                  zeitbudget=C.KLEIN_ZEITBUDGET if klein else C.GROSS_ZEITBUDGET)


def regeln_fuer(g: I.Graph) -> tuple:
    return N.REGELN if g.n <= C.AUFZAEHL_MAX_N else tuple(r for r in N.REGELN if r not in N.AUFZAEHL_REGELN)


# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

def verdict_luecke(grad_wert, optimum, grad_ganz: bool, anzahl: int, runden: int, status: str, ende_ganz: bool) -> tuple:
    """Was fehlt dem Grad-LP auf dieser Instanz, und was schließt das Nachladen (Padberg–Rao, alle je Runde)?"""
    nach = f"{ungleichungen(anzahl)} in {runden} {'Runde' if runden == 1 else 'Runden'} (Padberg–Rao, alle je Runde)"
    if optimum is None:
        return "warning", "Das Optimum ist hier nicht bestimmt (Rechengrenze erreicht); deshalb nennt die Demo keine Lücke."
    if grad_wert <= optimum + N.WERT_TOL:
        if grad_ganz:
            return "success", f"Hier fehlt für dieses Ziel nichts: LP-Wert und Optimum sind gleich ({zahl(optimum)}), und die Lösung ist ganzzahlig."
        zusatz = f" Padberg–Rao lädt trotzdem {nach} nach, bis die Lösung ganzzahlig ist." if anzahl and ende_ganz else ""
        return "info", (f"Der Wert stimmt schon: LP-Wert und Optimum sind gleich ({zahl(optimum)}). Die gelieferte Lösung ist aber gebrochen "
                        f"(es gibt mehrere beste LP-Lösungen).{zusatz}")
    kopf = f"LP-Wert {zahl(grad_wert)}, Optimum {zahl(optimum)} (Lücke {prozent(100 * (grad_wert - optimum) / optimum, 2)})"
    if status == "fertig" and ende_ganz:
        return "success", f"{kopf}: nach {nach} ist die Lösung ganzzahlig und optimal."
    return "warning", f"{kopf}: nach {nach} ist die Rechnung abgebrochen, bevor die Lösung ganzzahlig war."


def zeile_zu(s: Settings, abschnitt: str):
    """Schlüssel der vorgerechneten Zeile, die genau zu den Einstellungen passt (Familie, n, p bzw. Reichweite, Gewichte), sonst None."""
    for key, z in tabellen()[abschnitt].items():
        if z["familie"] != s.familie or z["n"] != s.n or z["gewichte"] != (s.gw if s.familie == "gnp" else s.kw):
            continue
        if "param" not in z:                                   # große Graphen: p = 4/(n - 1)
            if abs(s.p / 100 - 4 / (s.n - 1)) < 1e-9:
                return key
        elif (s.familie == "gnp" and abs(z["param"] - s.p / 100) < 1e-9) or (s.familie == "karte" and z["param"] == s.r):
            return key
    return None


# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Facettenbild:
    mengen: tuple          # Facettenmengen (aufsteigend nach Größe, dann Knoten)
    gradknoten: tuple
    alle: int              # Zahl der ungeraden Mengen mit mindestens drei Knoten


def facettenbild(g: I.Graph) -> Facettenbild:
    mengen = sorted((AZ.menge_aus_maske(m) for m in FA.facettenmengen(g.n, g.kanten)), key=lambda s: (len(s), sorted(s)))
    return Facettenbild(tuple(mengen), tuple(FA.gradknoten(g.n, g.kanten)), AZ.anzahl_ungerader_mengen(g.n))


@dataclass(frozen=True)
class Mengenbefund:
    ungerade: bool
    gross_genug: bool
    ohne_matching: tuple      # Knoten v, nach deren Entfernen U - v kein perfektes Matching hat
    trennend: tuple           # Knoten v, nach deren Entfernen U - v nicht zusammenhängt
    zusammenhaengend: bool
    facette: bool


def pruefe_menge(g: I.Graph, menge) -> Mengenbefund:
    adj = FA.nachbarmasken(g.n, g.kanten)
    has = FA.tabelle_perfekter_matchings(g.n, adj)
    maske = AZ.maske_aus_menge(menge)
    ungerade, gross = len(menge) % 2 == 1, len(menge) >= 3
    ohne = tuple(FA.knoten_ohne_perfektes_matching(maske, has)) if ungerade and gross else ()
    trennend = tuple(FA.trennende_knoten(maske, adj))
    return Mengenbefund(ungerade, gross, ohne, trennend, FA.zusammenhaengend(maske, adj), FA.ist_facettenmenge(maske, adj, has))


def verdict_facetten(anzahl_facetten: int, alle: int) -> tuple:
    if alle == 0:
        return "info", "Dieser Graph hat keine ungerade Menge mit mindestens drei Knoten."
    if anzahl_facetten == 0:
        return "success", f"Keine der {zahl_gruppiert(alle)} ungeraden Mengen ist eine eigene Facette: die Gradschranken genügen (der Graph ist bipartit)."
    if anzahl_facetten == 1:
        return "info", f"Von {zahl_gruppiert(alle)} ungeraden Mengen ist genau eine eine Facette."
    return "info", f"Von {zahl_gruppiert(alle)} ungeraden Mengen sind {zahl_gruppiert(anzahl_facetten)} Facetten."


def zahl_gruppiert(n: int) -> str:
    """Ganze Zahl mit schmalem Tausenderzeichen (Punkt), deutsch."""
    return f"{n:,}".replace(",", ".")


# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

def verdict_regeln(mediane: dict, mit_luecke: int, zaehlstand: str, zeilenname: str) -> tuple:
    """Mediane der drei Aufzählregeln (kleinste, zufall, groesste) über dieselben Graphen: macht die Regel einen Unterschied?"""
    werte = [mediane[N.KLEINSTE], mediane[N.ZUFALL], mediane[N.GROESSTE]]
    klein, gross = min(werte), max(werte)
    stand = C.ZAEHLSTAND_NAMEN[zaehlstand]
    tripel = f"{zahl(werte[0], 1)}, {zahl(werte[1], 1)} oder {zahl(werte[2], 1)}"
    if klein > 0 and gross >= 3 * klein:
        return "warning", (f"Dieselben {mit_luecke} Graphen ({zeilenname}): im Median {tripel} Ungleichungen {stand} (Aufzählen: kleinste, Zufall, "
                           "größte Menge). Ohne Auswahlregel ist die Zahl keine Aussage.")
    return "info", (f"Hier macht die Regel wenig Unterschied: im Median {tripel} Ungleichungen {stand} (kleinste, Zufall, größte), auf "
                    f"{mit_luecke} Graphen ({zeilenname}). Das hängt an der Familie.")


def verdict_regel_instanz(name: str, zaehl, status: str, zaehlstand: str, optimum_bekannt: bool = True) -> tuple:
    """Ein Lauf auf dem aktuellen Graphen."""
    stand = C.ZAEHLSTAND_NAMEN[zaehlstand]
    if not optimum_bekannt and zaehlstand == "bis_wert":
        return "warning", f"{name}: das Optimum ist nicht bestimmt, also auch nicht, wann der Wert stimmt."
    if status != "fertig" and (zaehlstand == "bis_ende" or zaehl is None):
        return "warning", f"{name}: auf diesem Graphen nicht bestimmt (Runden- oder Zeitgrenze erreicht)."
    if zaehl is None:
        return "warning", f"{name}: der Wert stimmt auf diesem Graphen nie, die Regel findet vorher nichts mehr."
    return "info", f"Auf diesem Graphen ({name}): {ungleichungen(zaehl)} nachgeladen, {stand}."


def zaehle(lauf: N.Lauf, optimum, zaehlstand: str):
    """Zahl der Ungleichungen im gewählten Zählstand oder None (nicht bestimmt bzw. nie erreicht)."""
    if zaehlstand == "bis_ende":
        return lauf.anzahl if lauf.status == "fertig" else None
    bis = lauf.bis_zum_wert(optimum)
    return None if bis is None else bis[1]


# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

def verdict_paritaet(zeile: dict, zeilenname: str) -> tuple:
    """Schließt die eine Menge aller Knoten die Wertlücke? Aus einer vorgerechneten Häufigkeitszeile."""
    n, mit, geprueft, schliesst = zeile["n"], zeile["mit_luecke"], zeile["v_geprueft"], zeile["v_schliesst"]
    if n % 2 == 0:
        return "info", (f"{zeilenname}: bei geradem n gibt es keine ungerade Menge aller Knoten; trotzdem haben {mit} von {zeile['instanzen']} "
                        "Graphen eine Wertlücke.")
    if mit == 0:
        return "info", f"{zeilenname}: keine der {zeile['instanzen']} Instanzen hat eine Wertlücke."
    if schliesst >= 0.5 * geprueft:
        return "info", (f"{zeilenname}: in {schliesst} von {geprueft} Fällen mit Wertlücke schließt die eine Ungleichung aller Knoten die ganze "
                        "Wertlücke.")
    return "warning", (f"{zeilenname}: die Ungleichung aller Knoten schließt die Wertlücke nur in {schliesst} von {geprueft} Fällen mit Wertlücke. "
                       "Hier erklärt die Parität die Lücke meist nicht.")


def v_allein(g: I.Graph, optimum):
    """Bei ungeradem n: LP-Wert mit den Gradschranken und nur der Ungleichung aller Knoten, sonst None."""
    if g.n % 2 == 0 or optimum is None:
        return None
    wert, _ = LP.loese(g.n, g.kanten, g.gewichte, [frozenset(range(g.n))])
    return wert


def verdict_v_allein(grad_wert, v_wert, optimum) -> tuple:
    if optimum is None:
        return "warning", "Das Optimum ist nicht bestimmt."
    if v_wert is None:
        return "info", "Auf diesem Graphen ist n gerade: die Menge aller Knoten ist nicht ungerade."
    if grad_wert <= optimum + N.WERT_TOL:
        return "info", "Auf diesem Graphen gibt es keine Wertlücke, die die Ungleichung aller Knoten schließen könnte."
    if v_wert <= optimum + N.WERT_TOL:
        return "success", f"Auf diesem Graphen senkt die eine Ungleichung aller Knoten den LP-Wert von {zahl(grad_wert)} auf das Optimum {zahl(optimum)}."
    wirkung = f"der LP-Wert bleibt bei {zahl(grad_wert)}" if v_wert >= grad_wert - N.WERT_TOL else f"LP-Wert {zahl(grad_wert)} sinkt auf {zahl(v_wert)}"
    return "warning", f"Auf diesem Graphen reicht die Ungleichung aller Knoten nicht: {wirkung}, das Optimum ist {zahl(optimum)}."


# --- Experiment 5 ---------------------------------------------------------------------------------------------------------------------------

def verdict_trennen(pr_anzahl: int, pr_status: str, komp_anzahl: int, komp_status: str, komp_runden: int, komp_rest, komp_wert_stimmt) -> tuple:
    """Padberg–Rao gegen die Komponentenregel (beide alle je Runde) auf einem Graphen. `komp_rest`: größte Verletzung, die Padberg–Rao am Ende
    der Komponentenregel noch findet (None = nichts); `komp_wert_stimmt`: True/False/None (Optimum unbekannt)."""
    if pr_status != "fertig":
        return "warning", "Padberg–Rao ist hier an der Runden- oder Zeitgrenze abgebrochen: nicht bestimmt."
    if komp_status != "fertig":
        return "warning", (f"Padberg–Rao: {ungleichungen(pr_anzahl)}. Die Komponentenregel ist nach {komp_runden} Runden an der Grenze "
                           "abgebrochen; ihre Zahl ist nicht bestimmt.")
    if komp_rest is not None:
        folge = " Der LP-Wert liegt noch über dem Optimum." if komp_wert_stimmt is False else ""
        return "warning", (f"Die Komponentenregel findet nichts mehr, obwohl noch eine Ungleichung um {zahl(komp_rest, 3)} verletzt ist "
                           f"(Padberg–Rao findet sie).{folge} Padberg–Rao: {ungleichungen(pr_anzahl)}, Komponentenregel: {ungleichungen(komp_anzahl)}.")
    if komp_anzahl <= pr_anzahl:
        return "info", f"Auf diesem Graphen reicht die einfache Regel: Komponentenregel {ungleichungen(komp_anzahl)}, Padberg–Rao {ungleichungen(pr_anzahl)}."
    return "info", (f"Auf diesem Graphen: Padberg–Rao {ungleichungen(pr_anzahl)}, Komponentenregel {komp_anzahl}. Beide finden am Ende nichts "
                    "Verletztes mehr.")


# --- Experiment 6 ---------------------------------------------------------------------------------------------------------------------------

SYSTEM_NAMEN = {
    "mengen": "Gradschranken und alle x(E[U])",
    "facetten": "nur die Facettenzeilen",
    "perfekt": "perfektes Matching mit x(E[U])",
    "schnitt": "perfektes Matching in Schnittform",
}
TDI_GEWICHTE_NAMEN = {"eins": "alle 1", "0..3": "0 bis 3", "0..20": "0 bis 20"}
TDI_GRAPH_NAMEN = {"K4": "K4", "K5": "K5", "K6": "K6", "K7": "K7", "G7": "G(7; 0,5), je Versuch neu", "G8": "G(8; 0,5), je Versuch neu"}


def tdi_zeile(graph: str, system: str, gewichte: str):
    for z in tabellen()["tdi"]:
        if z["graph"] == graph and z["system"] == system and z["gewichte"] == gewichte:
            return z
    return None


def verdict_tdi(zeile: dict) -> tuple:
    fehl = zeile["versuche"] - zeile["ganzzahlig_gleich_gut"] - zeile["ohne_beweis"]
    kopf = f"{TDI_GRAPH_NAMEN[zeile['graph']]}, {SYSTEM_NAMEN[zeile['system']]}, Zielgewichte {TDI_GEWICHTE_NAMEN[zeile['gewichte']]}"
    if zeile["ohne_beweis"]:
        return "warning", f"{kopf}: in {zeile['ohne_beweis']} Versuchen nicht bestimmt (Zeitgrenze)."
    if zeile["system"] == "schnitt":
        if fehl == 0:
            return "warning", (f"{kopf}: in {zeile['versuche']} Versuchen kein Fehlfall, obwohl das System nicht TDI ist (K4 mit Gewicht 1 "
                               "zeigt es). Zufällige Zielgewichte finden den Fehler nicht zuverlässig.")
        return "warning", f"{kopf}: in {fehl} von {zeile['versuche']} Versuchen gibt es kein ganzzahliges Dual mit dem richtigen Wert."
    if fehl == 0:
        return "info", (f"{kopf}: in {zeile['versuche']} {'Versuch' if zeile['versuche'] == 1 else 'Versuchen'} gab es immer ein ganzzahliges "
                        "Dual mit dem richtigen Wert. Das ist eine Stichprobe; dass es immer gilt, ist der Satz von Cunningham und Marsh.")
    return "error", f"{kopf}: in {fehl} Versuchen fehlt ein ganzzahliges Dual. Das widerspräche dem Satz; bitte melden."


@dataclass(frozen=True)
class TdiEinzelfall:
    bestes: object        # bestes (perfektes) Matching
    lp_wert: object
    lp_y_ganz: object     # ist das Dual des Lösers ganzzahlig?
    ganz_wert: object     # bestes ganzzahliges Dual oder None


def tdi_einzelfall(n: int, system: str, gewichte) -> TdiEinzelfall:
    kanten = D.vollstaendiger_graph(n)
    zeilen = D.system_zeilen(n, kanten, system)
    perfekt = system in ("perfekt", "schnitt")
    bestes = D.bestes_gewicht(n, kanten, gewichte, perfekt)
    wert, y = D.duales(zeilen, gewichte, False)
    ganz, _ = D.duales(zeilen, gewichte, True)
    return TdiEinzelfall(bestes, wert, None if y is None else bool(all(abs(v - round(v)) < 1e-6 for v in y)), ganz)


def verdict_tdi_einzelfall(fall: TdiEinzelfall, system: str) -> tuple:
    if fall.lp_wert is None or fall.ganz_wert is None:
        return "warning", "Nicht bestimmt (Zeitgrenze)."
    if abs(fall.ganz_wert - fall.bestes) < 1e-6:
        return "success", f"Es gibt ein ganzzahliges Dual mit dem Wert {zahl(fall.bestes)}, gleich dem besten Matching."
    return "warning", (f"Bestes Matching {zahl(fall.bestes)}, LP-Dual {zahl(fall.lp_wert)}, aber laut HiGHS-MILP (in der App ohne zweiten Löser) hat das beste "
                       f"ganzzahlige Dual den Wert {zahl(fall.ganz_wert)}: Danach gibt es in diesem System ({SYSTEM_NAMEN[system]}) hier kein ganzzahliges Dualoptimum.")


@dataclass(frozen=True)
class Bluetenbefund:
    zulaessig: bool
    dualwert: float
    primal: float
    lp_wert: object
    gleiche_preise: bool


def bluetenbeispiel():
    b = tabellen()["bluete"]["beispiel"]
    g = I.Graph(b["n"], tuple(tuple(e) for e in b["kanten"]), tuple(b["gewinn"]), tuple(tuple(p) for p in b["punkte"]),
                tuple(str(i + 1) for i in range(b["n"])))
    return g, b


def pruefe_bluete() -> Bluetenbefund:
    """Die vorgerechneten Preise des gewichteten Blossom-Verfahrens an der Beispielkarte, hier live geprüft: dual zulässig, gleicher Wert wie
    die gewählten Paare und wie das LP mit fester Paarzahl."""
    g, b = bluetenbeispiel()
    knotenpreise, mengenpreise, paarpreis = D.dual_aus_bluetenpreisen(b["y_doppelt"], [(s, w) for s, w in b["z"]])
    zulaessig, dualwert = D.pruefe_dual(g.kanten, b["gewinn"], b["k"], knotenpreise, mengenpreise, paarpreis)
    primal = sum(b["gewinn"][g.kanten.index(tuple(sorted(p)))] for p in b["paare"])
    lp = D.lp_feste_paarzahl(g.n, g.kanten, b["gewinn"], b["k"])
    if lp is None:
        return Bluetenbefund(zulaessig, dualwert, primal, None, False)
    wert, mengen, preise = lp
    eigene = {frozenset(s): w for s, w in mengenpreise}
    gleich = all(abs(preise[j] - eigene.get(s, 0.0)) < 1e-6 for j, s in enumerate(mengen))
    return Bluetenbefund(zulaessig, dualwert, primal, wert, gleich)


def verdict_bluete(b: Bluetenbefund) -> tuple:
    if b.lp_wert is None:
        return "warning", "Das LP zur Probe wurde nicht gelöst."
    if not (b.zulaessig and abs(b.dualwert - b.primal) < 1e-9 and abs(b.lp_wert - b.primal) < 1e-6):
        return "error", "Die Preise sind kein optimales Dual. Das widerspräche der Messreihe; bitte melden."
    schluss = ("Der Löser liefert hier dieselben Mengenpreise." if b.gleiche_preise
               else "HiGHS liefert hier andere Mengenpreise: das Dual ist nicht eindeutig.")
    return "success", (f"Die Preise sind dual zulässig, ihr Wert {zahl(b.dualwert)} ist gleich dem Gewicht der Paare und dem LP-Wert: sie sind "
                       f"ein optimales Dual dieser Ungleichungen. {schluss}")
