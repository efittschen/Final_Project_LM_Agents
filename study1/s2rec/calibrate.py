from __future__ import annotations

from .s2api import S2List
from .scorer import Query, fit_weights

CalibratedQuery = Query


def calibrate(s2list: S2List, device: str | None = None) -> Query:
    """Fit word weights and the gate on the query's own S2 list."""
    return Query(s2list.query, fit_weights([s2list], device=device), device=device).attach(s2list)
