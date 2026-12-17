from __future__ import annotations

import pandas as pd


P1_SWAP_COLUMNS = [
    "participant1_name",
    "participant1_games_won",
    "participant1_sets_won",
    "participant1_is_home",
    "participant1_odds",
]
P2_SWAP_COLUMNS = [
    "participant2_name",
    "participant2_games_won",
    "participant2_sets_won",
    "participant2_is_home",
    "participant2_odds",
]


def reorder_participants_alphabetically(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    swap = out["participant1_name"].astype(str) > out["participant2_name"].astype(str)
    out["was_participant_order_swapped"] = swap.astype(int)
    out["is_participant1_winner"] = (~swap).astype(int)
    if swap.any():
        p1_values = out.loc[swap, P1_SWAP_COLUMNS].to_numpy(copy=True)
        p2_values = out.loc[swap, P2_SWAP_COLUMNS].to_numpy(copy=True)
        out.loc[swap, P1_SWAP_COLUMNS] = p2_values
        out.loc[swap, P2_SWAP_COLUMNS] = p1_values
    return out


def add_home_advantage(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["home_adv"] = out["participant1_is_home"].astype(int) - out["participant2_is_home"].astype(int)
    return out


def validate_reordered_participants(df: pd.DataFrame) -> pd.DataFrame:
    checks = [
        {
            "check": "participant1_name <= participant2_name",
            "passed": bool((df["participant1_name"].astype(str) <= df["participant2_name"].astype(str)).all()),
            "bad_count": int(
                (df["participant1_name"].astype(str) > df["participant2_name"].astype(str)).sum()
            ),
        },
        {
            "check": "is_participant1_winner in {0,1}",
            "passed": bool(df["is_participant1_winner"].isin([0, 1]).all()),
            "bad_count": int((~df["is_participant1_winner"].isin([0, 1])).sum()),
        },
        {
            "check": "was_participant_order_swapped in {0,1}",
            "passed": bool(df["was_participant_order_swapped"].isin([0, 1]).all()),
            "bad_count": int((~df["was_participant_order_swapped"].isin([0, 1])).sum()),
        },
        {
            "check": "home_adv in {-1,0,1}",
            "passed": bool(df["home_adv"].isin([-1, 0, 1]).all()),
            "bad_count": int((~df["home_adv"].isin([-1, 0, 1])).sum()),
        },
        {
            "check": "home_adv = participant1_is_home - participant2_is_home",
            "passed": bool(
                (
                    df["home_adv"]
                    == df["participant1_is_home"].astype(int) - df["participant2_is_home"].astype(int)
                ).all()
            ),
            "bad_count": int(
                (
                    df["home_adv"]
                    != df["participant1_is_home"].astype(int) - df["participant2_is_home"].astype(int)
                ).sum()
            ),
        },
    ]
    return pd.DataFrame(checks)


def preprocess_matches(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = reorder_participants_alphabetically(df)
    out = add_home_advantage(out)
    return out, validate_reordered_participants(out)
