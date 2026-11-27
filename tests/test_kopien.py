"""Kopien stimmen mit ihrer Quelle überein (übersprungen, wenn die Quelle nicht neben dem Repo liegt)."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PROJEKTE = ROOT.parent


def _lies(pfad: Path) -> str:
    return pfad.read_text(encoding="utf-8").replace("\r\n", "\n")


def _quelle(*teile) -> Path:
    pfad = PROJEKTE.joinpath(*teile)
    if not pfad.exists():
        pytest.skip(f"Quelle {pfad} liegt nicht neben dem Repo")
    return pfad


def test_rng_ist_die_vorlage():
    assert _lies(ROOT / "mpt_rng.py") == _lies(_quelle("sebastianhanisch-website", "tools", "templates", "rng_splitmix64_exact.py"))


@pytest.mark.parametrize("datei", ["modul_frisch.py", "tests/test_modul_frisch.py"])
def test_modul_frisch_ist_die_kopie(datei):
    assert _lies(ROOT / datei) == _lies(_quelle("taktik-muster-demo", *datei.split("/")))


def test_blossom_kopie_ab_dem_code_wie_die_quelle():
    marke = "from dataclasses import dataclass\n"
    quelle = _lies(_quelle("weighted-blossom-demo", "wb_blossom.py"))
    kopie = _lies(ROOT / "tools" / "mpt_bluete_quelle.py")
    assert kopie[kopie.index(marke):] == quelle[quelle.index(marke):]


def test_trennverfahren_hat_keine_eigenen_abhaengigkeiten():
    """mpt_trennung.py wird von einer anderen Demo kopiert: nur numpy, scipy und die Standardbibliothek, kein Streamlit."""
    import ast

    baum = ast.parse(_lies(ROOT / "mpt_trennung.py"))
    namen = {a.name.split(".")[0] for k in ast.walk(baum) if isinstance(k, ast.Import) for a in k.names}
    namen |= {k.module.split(".")[0] for k in ast.walk(baum) if isinstance(k, ast.ImportFrom) and k.module}
    assert namen <= {"numpy", "scipy"}
