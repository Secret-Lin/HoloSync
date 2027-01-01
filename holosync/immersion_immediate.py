"""V6. First irreversible response during a spatial preview. No live scene input."""
import re

from . import immersion_spatial as spatial
from .immersion_spatial import FRAME_MS, MS, require

N = 40
RATINGS = (22, 40)
DEADLINE_MS = 3 * FRAME_MS


def check_slot(slot):
    require(isinstance(slot, str) and re.fullmatch(r"I(?:0[1-9]|[1-9]\d{1,2})", slot, re.ASCII),
            "Choose I01 through I999.")


def validate_pair(pair):
    return spatial.validate_pair(pair, version=6, slot_check=check_slot)


def packet(bank, entry, index, token):
    p = spatial.packet(bank, entry, index, token)
    require(p["question"] == "Q1" and p["mode"] in ("T2", "T3")
            and p["block"] == (0 if index <= 4 else 1 if index <= 22 else 2)
            and p["practice"] == (index <= 4), "Invalid immediate stimulus")
    p.update(total=N, deadline_ms=DEADLINE_MS)
    return p


def evidence(row, index):
    return spatial.evidence(row, index, ratings=RATINGS, immediate=True)


class Store(spatial.Store):
    version, total, ratings, deadline_ms = 6, N, RATINGS, DEADLINE_MS
    check_slot = staticmethod(check_slot)
    validate_pair = staticmethod(validate_pair)
    packet = staticmethod(packet)
    evidence = staticmethod(evidence)
