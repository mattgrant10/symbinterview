from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class StrengthModelFit:
    model_name: str
    include_home: bool
    fit_intercept: bool
    strengths: pd.DataFrame
    summary: dict[str, Any]
    parameters: pd.DataFrame
    component_summary: pd.DataFrame

    def strength_map(self) -> dict[str, float]:
        return dict(zip(self.strengths["player"], self.strengths["strength"]))
