import pandas as pd

from tennis_quant.schema import REQUIRED_RAW_COLUMNS, validate_raw_schema


def _raw_frame():
    return pd.DataFrame(
        {
            "start_date": ["2024-01-01"],
            "tournament_name": ["X"],
            "surface": ["Hard"],
            "best_of": [3],
            "round_name": ["Final"],
            "participant1_name": ["B"],
            "participant2_name": ["A"],
            "participant1_games_won": [12],
            "participant2_games_won": [8],
            "participant1_sets_won": [2],
            "participant2_sets_won": [0],
            "participant1_is_home": [0],
            "participant2_is_home": [1],
            "participant1_odds": [1.5],
            "participant2_odds": [2.5],
        }
    )


def test_required_columns_pass():
    df = _raw_frame()
    assert set(REQUIRED_RAW_COLUMNS).issubset(df.columns)
    assert validate_raw_schema(df).empty


def test_invalid_home_flags_and_non_positive_odds_are_reported():
    df = _raw_frame()
    df.loc[0, "participant1_is_home"] = 2
    df.loc[0, "participant2_odds"] = 0
    issues = validate_raw_schema(df)
    assert "home flag must be 0 or 1" in set(issues["issue"])
    assert "odds must be positive" in set(issues["issue"])
