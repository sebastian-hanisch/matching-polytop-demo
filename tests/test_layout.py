"""Layout: fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Je nach Graph sind Regler ausgeblendet; jeder Regler wird deshalb von einem Preset aus geändert, bei dem er sichtbar ist."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import mpt_constants as C
import mpt_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")
# Preset, bei dem der Regler sichtbar ist
SICHTBAR_IN = {"familie_select": "Hantel", "n_slider": "Dichter Zufallsgraph (15)", "p_slider": "Dichter Zufallsgraph (15)",
               "gw_select": "Dichter Zufallsgraph (15)", "seed_input": "Dichter Zufallsgraph (15)", "r_slider": "Karte mit Nähe (15)",
               "kw_select": "Karte mit Nähe (15)"}


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def _neuer_wert(key, regler):
    if key == "familie_select":
        return "gnp"        # Zufallsgraph mit Standardwerten: kein Preset
    if key == "gw_select":
        return "1-100" if regler.value != "1-100" else "eins"
    if key == "kw_select":
        return "eins" if regler.value != "eins" else "naehe"
    if key == "seed_input":
        return regler.value + 1
    spec = P.SETTING_SPECS[key]
    schritt = P.STEPS.get(key, 1)
    return regler.value + schritt if regler.value + schritt <= spec.hi else regler.value - schritt


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    for name in C.PRESETS:
        at = _app()
        at.sidebar.button(key=f"preset_{name}").click().run()
        schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
        assert schluessel <= set(P.SETTING_SPECS), schluessel - set(P.SETTING_SPECS)
        familie = C.PRESETS[name]["familie"]
        assert schluessel == {"familie_select", *P.SICHTBAR.get(familie, ())}, name


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    name = SICHTBAR_IN[state_key]
    at.sidebar.button(key=f"preset_{name}").click().run()
    regler = _regler(at, state_key)
    regler.set_value(_neuer_wert(state_key, regler)).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert "primary" not in _typen(at).values()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_ausgeblendete_regler_behalten_ihren_wert():
    at = _app()
    at.sidebar.button(key="preset_Dichter Zufallsgraph (15)").click().run()
    _regler(at, "n_slider").set_value(11).run()
    _regler(at, "familie_select").set_value("hantel").run()
    _regler(at, "familie_select").set_value("gnp").run()
    assert not at.exception
    assert _regler(at, "n_slider").value == 11


def test_permalink_wird_begrenzt_und_eingerastet():
    at = AppTest.from_file(APP, default_timeout=300)
    for key, wert in {"graph": "karte", "n": "500", "r": "43", "kw": "eins", "seed": "-4"}.items():
        at.query_params[key] = wert
    at.run()
    assert not at.exception
    assert _regler(at, "n_slider").value == C.N_MAX and _regler(at, "r_slider").value == 45
    assert _regler(at, "seed_input").value == 0 and _regler(at, "kw_select").value == "eins"


def test_unsinn_im_permalink_wird_ignoriert():
    at = AppTest.from_file(APP, default_timeout=300)
    for key, wert in {"graph": "quark", "n": "abc"}.items():
        at.query_params[key] = wert
    at.run()
    assert not at.exception and _regler(at, "familie_select").value == "hantel"
