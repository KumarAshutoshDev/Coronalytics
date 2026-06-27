from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import List

import pandas as pd


class InstabilityLadderState(Enum):
    GREEN = auto()
    YELLOW = auto()
    ORANGE = auto()
    RED = auto()
    CRITICAL = auto()


STATE_COLORS = {
    InstabilityLadderState.GREEN: "#2ecc71",
    InstabilityLadderState.YELLOW: "#f1c40f",
    InstabilityLadderState.ORANGE: "#e67e22",
    InstabilityLadderState.RED: "#e74c3c",
    InstabilityLadderState.CRITICAL: "#cc785c",
}

ALERT_MESSAGES = {
    InstabilityLadderState.GREEN: "Quiet Sun – no precursor signatures detected.",
    InstabilityLadderState.YELLOW: "Thermal Instability Building – SXR flux rising above quiet-Sun baseline.",
    InstabilityLadderState.ORANGE: "Sustained EM Rise – FAI crossing moderate threshold, monitor closely.",
    InstabilityLadderState.RED: "Non-Thermal Ignition – NRI spike detected; flare imminent.",
    InstabilityLadderState.CRITICAL: "Eruption likely < 15 min – CRITICAL alert issued.",
}


@dataclass
class LadderReading:
    state: InstabilityLadderState
    alert: str


def _classify(fai: float, nri_sigma: float) -> InstabilityLadderState:
    if nri_sigma >= 3.0 or fai >= 0.75:
        return InstabilityLadderState.CRITICAL
    if nri_sigma >= 2.0 or fai >= 0.60:
        return InstabilityLadderState.RED
    if nri_sigma >= 1.2 or fai >= 0.45:
        return InstabilityLadderState.ORANGE
    if nri_sigma >= 0.7 or fai >= 0.28:
        return InstabilityLadderState.YELLOW
    return InstabilityLadderState.GREEN


def replay_ladder(
    fai: pd.Series,
    nri_sigma: pd.Series,
) -> List[LadderReading]:
    readings: List[LadderReading] = []
    current = InstabilityLadderState.GREEN
    for f, n in zip(fai, nri_sigma):
        if not (pd.notna(f) and pd.notna(n)):
            readings.append(LadderReading(current, ALERT_MESSAGES[current]))
            continue
        new = _classify(float(f), float(n))
        # Ladder can only advance one step at a time (hysteresis)
        if new.value > current.value + 1:
            new = InstabilityLadderState(current.value + 1)
        # Relaxation: allow drop of only 1 step per tick
        elif new.value < current.value - 1:
            new = InstabilityLadderState(current.value - 1)
        current = new
        readings.append(LadderReading(current, f"{current.name} – {ALERT_MESSAGES[current]}"))
    return readings
