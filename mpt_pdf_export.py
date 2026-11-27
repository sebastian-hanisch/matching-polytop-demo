"""PDF-Bericht eines Laufs (fpdf2, Kernschrift: nur Zeichen aus Latin-1)."""

from fpdf import FPDF

from mpt_evaluation import mengen_name, prozent, zahl

_ERSATZ = {"–": "-", "—": "-", "„": '"', "“": '"', "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4", "·": "*", "≤": "<=", "≥": ">=", "→": "->"}
MAX_ZEILEN = 60


def latin1(text: str) -> str:
    for alt, neu in _ERSATZ.items():
        text = text.replace(alt, neu)
    return text.encode("latin-1", "replace").decode("latin-1")


def _absatz(pdf, text, hoehe=6, **kw):
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, hoehe, latin1(text), **kw)


def erzeuge_pdf(analyse, graph_text: str, verdikt: str) -> bytes:
    g, lauf = analyse.graph, analyse.lauf
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    _absatz(pdf, "Matching-Polytop: Nachladen von Ungleichungen für ungerade Mengen", 8)
    pdf.set_font("Helvetica", "", 11)
    _absatz(pdf, f"Graph: {graph_text}; {g.n} Knoten, {g.m} Kanten.")
    kopf = f"LP-Wert mit den Gradschranken: {zahl(analyse.grad_wert, 4)}. Optimum: {zahl(analyse.optimum)}."
    if analyse.luecke is not None:
        kopf += f" Lücke: {prozent(analyse.luecke, 2)} des Optimums."
    _absatz(pdf, kopf)
    _absatz(pdf, verdikt.replace("**", ""))
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    _absatz(pdf, "Schritte (Padberg-Rao, alle je Runde)", 7)
    pdf.set_font("Helvetica", "", 10)
    for i, s in enumerate(lauf.schritte[:MAX_ZEILEN]):
        neu = ", ".join(mengen_name(g, m) for m in s.neu) if s.neu else "nur Gradschranken"
        _absatz(pdf, f"Schritt {i}: LP-Wert {zahl(s.wert, 4)}; {neu}", 5)
    if len(lauf.schritte) > MAX_ZEILEN:
        _absatz(pdf, f"... und {len(lauf.schritte) - MAX_ZEILEN} weitere Schritte.", 5)
    if analyse.auswahl:
        pdf.ln(2)
        paare = ", ".join(f"{g.namen[g.kanten[j][0]]}-{g.namen[g.kanten[j][1]]}" for j in analyse.auswahl)
        _absatz(pdf, f"Ein bestes Matching (Gewicht {zahl(analyse.optimum)}): {paare}", 5)
    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 9)
    _absatz(pdf, "Welche Ecke der Löser (HiGHS, dualer Simplex) bei mehreren Optima liefert, kann vom System abhängen; Zahl und Reihenfolge "
                 "der Ungleichungen können sich dann unterscheiden. sebastianhanisch.net", 5)
    return bytes(pdf.output())
