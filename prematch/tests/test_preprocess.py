import pandas as pd

from tennis_quant.preprocess import preprocess_matches


def test_participant_swapping_target_and_home_advantage():
    df = pd.DataFrame(
        {
            "participant1_name": ["Zed", "Adam"],
            "participant2_name": ["Adam", "Zed"],
            "participant1_games_won": [12, 12],
            "participant2_games_won": [8, 9],
            "participant1_sets_won": [2, 2],
            "participant2_sets_won": [0, 1],
            "participant1_is_home": [1, 0],
            "participant2_is_home": [0, 1],
            "participant1_odds": [1.4, 2.0],
            "participant2_odds": [3.0, 1.8],
        }
    )
    out, validation = preprocess_matches(df)
    assert out.loc[0, "participant1_name"] == "Adam"
    assert out.loc[0, "participant2_name"] == "Zed"
    assert out.loc[0, "participant1_games_won"] == 8
    assert out.loc[0, "participant2_games_won"] == 12
    assert out.loc[0, "is_participant1_winner"] == 0
    assert out.loc[1, "is_participant1_winner"] == 1
    assert out.loc[0, "home_adv"] == -1
    assert validation["passed"].all()
