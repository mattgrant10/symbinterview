from __future__ import annotations

from dataclasses import dataclass


FORECAST_START_DATE = "2020-01-01"
MIN_PLAYER_MATCHES = 10
RANDOM_SEED = 42


@dataclass(frozen=True)
class PipelineConfig:
    min_player_matches: int = MIN_PLAYER_MATCHES
    forecast_start_date: str = FORECAST_START_DATE
    max_optimizer_iter: int = 300
    quiet: bool = False
