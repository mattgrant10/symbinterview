from __future__ import annotations

import math

import numpy as np
import pandas as pd


def set_win_probability_from_game_probability(p_game: float, games_to_win: int = 6) -> float:
    """Approximate set probability as first to six games, ignoring tiebreak details."""
    p = float(np.clip(p_game, 1e-9, 1 - 1e-9))
    total = 0.0
    for loser_games in range(games_to_win):
        total += math.comb(games_to_win - 1 + loser_games, loser_games) * (p**games_to_win) * (
            (1 - p) ** loser_games
        )
    return float(np.clip(total, 0.0, 1.0))


def match_win_probability_from_set_probability(p_set: float, best_of: int = 3) -> float:
    p = float(np.clip(p_set, 1e-9, 1 - 1e-9))
    sets_needed = best_of // 2 + 1
    total = 0.0
    for lost_sets in range(sets_needed):
        total += math.comb(sets_needed - 1 + lost_sets, lost_sets) * (p**sets_needed) * (
            (1 - p) ** lost_sets
        )
    return float(np.clip(total, 0.0, 1.0))


def match_win_probability_from_game_probability(p_game: float, best_of: int = 3) -> float:
    return match_win_probability_from_set_probability(
        set_win_probability_from_game_probability(p_game), best_of=best_of
    )


def conversion_grid() -> pd.DataFrame:
    rows = []
    for p in np.linspace(0.35, 0.65, 31):
        p_set = set_win_probability_from_game_probability(float(p))
        for best_of in [3, 5]:
            rows.append(
                {
                    "p_game": float(p),
                    "p_set": p_set,
                    "best_of": best_of,
                    "p_match": match_win_probability_from_set_probability(p_set, best_of),
                }
            )
    return pd.DataFrame(rows)
