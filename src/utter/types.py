from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Voice:
    id: str
    name: str
    language: str
    notes: str


@dataclass(frozen=True)
class AudioResult:
    waveform: np.ndarray
    sample_rate: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        return self.waveform.size / self.sample_rate
