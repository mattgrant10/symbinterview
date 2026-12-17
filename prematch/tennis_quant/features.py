from __future__ import annotations

import numpy as np
import pandas as pd


def add_score_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["total_games"] = out["participant1_games_won"] + out["participant2_games_won"]
    out["total_sets"] = out["participant1_sets_won"] + out["participant2_sets_won"]
    out["games_per_set"] = out["total_games"] / out["total_sets"].replace(0, np.nan)
    return out


def add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    inv1 = 1.0 / out["participant1_odds"].astype(float)
    inv2 = 1.0 / out["participant2_odds"].astype(float)
    denom = inv1 + inv2
    out["p_market"] = inv1 / denom
    out["p_market_participant2"] = inv2 / denom
    out["market_probability_gap"] = (out["p_market"] - out["p_market_participant2"]).abs()
    out["market_probability_gap_bin"] = pd.cut(
        out["market_probability_gap"],
        bins=[-0.001, 0.10, 0.25, 0.50, 1.0],
        labels=["0-0.10", "0.10-0.25", "0.25-0.50", "0.50-1.00"],
    ).astype(str)
    return out


def add_all_features(df: pd.DataFrame) -> pd.DataFrame:
    return add_market_features(add_score_features(df))


def compute_player_match_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = (
        pd.concat([df["participant1_name"], df["participant2_name"]])
        .value_counts()
        .rename_axis("player")
        .reset_index(name="match_count")
        .sort_values(["match_count", "player"], ascending=[False, True])
    )
    return counts


def filter_matches_by_player_count(
    df: pd.DataFrame, minimum_required_player_matches: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts = compute_player_match_counts(df)
    count_map = counts.set_index("player")["match_count"]
    p1_count = df["participant1_name"].map(count_map)
    p2_count = df["participant2_name"].map(count_map)
    keep = (p1_count >= minimum_required_player_matches) & (p2_count >= minimum_required_player_matches)
    filtered = df.loc[keep].copy()
    distribution = (
        counts["match_count"]
        .describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
        .rename_axis("statistic")
        .reset_index(name="value")
    )
    summary = pd.DataFrame(
        [
            {
                "minimum_required_player_matches": minimum_required_player_matches,
                "matches_before_filter": len(df),
                "matches_after_filter": len(filtered),
                "matches_removed": len(df) - len(filtered),
                "retention_pct": len(filtered) / len(df) if len(df) else np.nan,
                "unique_players_before_filter": int(counts["player"].nunique()),
                "unique_players_after_filter": int(
                    pd.concat([filtered["participant1_name"], filtered["participant2_name"]]).nunique()
                ),
            }
        ]
    )
    return filtered, counts, distribution, summary
