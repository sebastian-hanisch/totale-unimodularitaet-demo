"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tum_instances as I  # noqa: E402


@pytest.fixture
def three_of_five():
    """5 Perioden, jede Schicht 3 in Folge, Bedarf 1, Kosten 1. Von Hand: x = 1/3 je Schicht, LP 5/3, ganzzahlig 2."""
    return I.matrix_for("gleich", 5, 3), np.ones(5, dtype=np.int64), np.ones(5, dtype=np.int64)


@pytest.fixture
def four_of_five():
    """4 von 5 in Folge, Kosten (2,3,3,3,4), Bedarf (2,1,2,0,2). Von Hand: LP 20/3, Summe 7/3, Summe 2 kostet 7, Summe 3 kostet 8."""
    return I.matrix_for("gleich", 5, 4), np.array([2, 3, 3, 3, 4]), np.array([2, 1, 2, 0, 2])


@pytest.fixture
def triangle():
    """Dreierring: 3 Perioden, jede Schicht deckt 2. Determinante 2."""
    return I.matrix_for("dreierring", 3, 2)
