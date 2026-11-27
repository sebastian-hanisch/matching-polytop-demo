"""App in allen Graphen und Auswahlfeldern, an den Reglerrändern, PDF und Beispiel-Knopf; dazu Textprüfungen am App-Quelltext."""

import os
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import mpt_constants as C
import mpt_evaluation as E
import mpt_nachladen as N
import mpt_pdf_export as PDF

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(query=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in (query or {}).items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def _ok(at):
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("familie", C.FAMILIEN)
def test_jeder_graph_laeuft_ohne_fehler(familie):
    _app({"graph": familie})


@pytest.mark.parametrize("query", [
    {"graph": "gnp", "n": "5", "p": "5"},
    {"graph": "gnp", "n": "101", "p": "100", "gw": "1-100"},
    {"graph": "gnp", "n": "101", "p": "5", "gw": "eins"},
    {"graph": "gnp", "n": "15", "p": "100", "gw": "eins"},
    {"graph": "karte", "n": "5", "r": "10"},
    {"graph": "karte", "n": "101", "r": "60", "kw": "eins"},
    {"graph": "gnp", "n": "16", "p": "30", "seed": "999999"},
])
def test_raender_der_regler(query):
    _app(query)


def test_alle_auswahlfelder_der_experimente():
    at = _app({"graph": "gnp", "n": "9", "p": "50", "gw": "eins", "seed": "3"})
    for regel in N.REGELN:
        at.selectbox(key="regel_klein").set_value(regel).run()
        _ok(at)
    at.radio(key="zaehlstand_radio").set_value("bis_ende").run()
    _ok(at)
    at.toggle(key="alle_regeln").set_value(True).run()
    _ok(at)
    for verfahren in (N.PR_ALLE, N.PR_EINE, N.KOMP_ALLE, N.KOMP_EINE):
        at.selectbox(key="verfahren_select").set_value(verfahren).run()
        _ok(at)
    for system in ("mengen", "facetten", "perfekt", "schnitt"):
        at.selectbox(key="tdi_system").set_value(system).run()
        _ok(at)
    at.selectbox(key="tdi_graph").set_value("K6").run()
    at.selectbox(key="tdi_gewichte").set_value("0..3").run()
    at.number_input(key="tdi_seed").set_value(17).run()
    _ok(at)


def test_regelzeilen_und_paritaetszeilen_alle_waehlbar():
    at = _app()
    for key in E.tabellen()["regeln"]:
        box = next(s for s in at.selectbox if s.label == "Instanzfamilie der vorgerechneten Reihe")
        box.set_value(key).run()
        _ok(at)
    for key in E.tabellen()["haeufigkeit"]:
        box = next(s for s in at.selectbox if s.label.startswith("Vorgerechnete Reihe"))
        box.set_value(key).run()
        _ok(at)


def test_facettenmenge_waehlen_und_eigene_menge():
    at = _app()
    at.radio(key="mengenart_True").set_value("eigene Menge wählen").run()
    _ok(at)
    wahl = next(m for m in at.multiselect if m.label == "Knoten der Menge U")
    for auswahl in ([], [0], [0, 1], [0, 1, 2, 3], [0, 1, 2, 3, 4], list(range(6))):
        wahl = next(m for m in at.multiselect if m.label == "Knoten der Menge U")
        wahl.set_value(auswahl).run()
        _ok(at)


def test_schritt_regler_der_hauptansicht():
    at = _app()
    schritt = next(s for s in at.slider if s.label == "Schritt (Runde des Nachladens)")
    schritt.set_value(int(schritt.max)).run()
    _ok(at)


def test_beispiel_laden_setzt_die_einstellungen():
    at = _app()
    at.button(key="beispiel_haengt").click().run()
    _ok(at)
    assert at.selectbox(key="familie_select").value == "gnp"
    assert at.slider(key="n_slider").value == 15 and at.slider(key="p_slider").value == 25 and at.number_input(key="seed_input").value == 139


def test_pdf_knopf_erzeugt_einen_bericht():
    at = _app()
    at.button(key="pdf_knopf").click().run()
    _ok(at)
    assert at.session_state["pdf"][1][:5] == b"%PDF-"


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_pdf_fuer_jedes_preset(name):
    pr = C.PRESETS[name]
    a = E.analyse(E.Settings(pr["familie"], pr["n"], pr["p"], pr["r"], pr["gw"], pr["kw"], pr["seed"]).bereinigt())
    daten = PDF.erzeuge_pdf(a, name + " – „Test“ ½", "Verdikt **fett** → ≤ ⅓")
    assert daten.startswith(b"%PDF-") and len(daten) > 800


def test_pdf_ersetzt_zeichen_ausserhalb_von_latin1():
    assert PDF.latin1("„a“ – ⅓ ≤ →").encode("latin-1")


def test_jede_regelbeschreibung_steht_auf_der_seite():
    at = _app({"graph": "k5"})
    tabelle = next(d.value for d in at.dataframe if "Was sie tut" in d.value.columns)
    assert list(tabelle["Regel"]) == [C.REGEL_NAMEN[r] for r in N.REGELN]
    assert list(tabelle["Was sie tut"]) == [C.REGEL_BESCHREIBUNG[r] for r in N.REGELN]
    assert all(tabelle["Beispiel Hantel (Reihenfolge der Mengen)"].str.len() > 0)
    assert any(C.REGEL_BESCHREIBUNG[N.PR_ALLE] in c.value for c in at.caption)


def test_formeln_jede_display_gleichung_in_eigenem_block_und_prozent_geschuetzt():
    quelle = Path(APP).read_text(encoding="utf-8")
    block = quelle[quelle.index('with st.expander("📐 Mathematische Formulierung")'):]
    gleichungen = re.findall(r"\$\$(.+?)\$\$", block, flags=re.S)
    assert len(gleichungen) >= 8
    for g in gleichungen:
        assert "$" not in g and not re.search(r"(?<!\\)%", g) and "\\qquad" not in g
    assert block.count("$$") == 2 * len(gleichungen)


def test_reihenfolge_der_abschnitte():
    at = _app()
    texte = [s.value for s in at.subheader]
    anfang = ["🔬 1.", "🔬 2.", "🔬 3.", "🔬 4.", "🔬 5.", "🔬 6.", "🚧 Wo"]
    assert len(texte) == len(anfang) and all(t.startswith(a) for t, a in zip(texte, anfang)), texte
    assert at.expander[0].label == "So funktioniert das Nachladen"
    assert [e.label for e in at.expander if e.label == "📐 Mathematische Formulierung"]
