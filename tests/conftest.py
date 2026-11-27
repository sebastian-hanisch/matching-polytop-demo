"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird.

Hantel: Dreiecke abc (0, 1, 2) und def (3, 4, 5) mit Gewicht 2 je Kante, Verbinder cd mit Gewicht 1. Von Hand: das beste Matching ist {ab, cd, ef} mit
Gewicht 5; mit nur den Gradschranken setzt das LP die sechs Dreieckskanten auf 1/2 (Wert 6)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import mpt_instanzen as I  # noqa: E402


@pytest.fixture
def hantel():
    return I.hantel()


@pytest.fixture
def k5():
    return I.k5()


@pytest.fixture
def halb():
    """Die gebrochene Lösung der Hantel: 1/2 auf den Dreiecken, 0 auf dem Verbinder (Kantenfolge ab ac bc cd de df ef)."""
    return (0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5)
