"""König-Reiter: größtes Matching und kleinste Knotenüberdeckung als ganzzahlige und gebrochene LPs auf der Inzidenzmatrix."""

from dataclasses import dataclass

import numpy as np

import tum_core
import tum_examples as E
import tum_tu


@dataclass(frozen=True)
class Koenig:
    nu: int                 # größtes Matching (Kanten ohne gemeinsamen Knoten)
    tau: int                # kleinste Knotenüberdeckung (Knoten, die jede Kante treffen)
    nu_lp: float
    tau_lp: float
    tu: tum_tu.TUResult


def solve_koenig(n: int, edges) -> Koenig:
    """Matching: max Summe y mit M y <= 1; Überdeckung: min Summe z mit M^T z >= 1 (M = Knoten-Kanten-Inzidenz)."""
    M = E.incidence(n, edges)
    m = len(edges)
    ones_e, ones_v = np.ones(m, dtype=np.int64), np.ones(n, dtype=np.int64)
    match_lp = tum_core.solve_lp(-M, -ones_e, -ones_v)
    match_ip = tum_core.solve_ip(-M, -ones_e, -ones_v)
    cover_lp = tum_core.solve_lp(M.T, ones_v, ones_e)
    cover_ip = tum_core.solve_ip(M.T, ones_v, ones_e)
    return Koenig(-match_ip.value, cover_ip.value, -match_lp.value, cover_lp.value, tum_tu.tu_test(M))
