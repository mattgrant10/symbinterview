import pandas as pd

from tennis_quant.features import add_all_features, filter_matches_by_player_count


def test_games_per_set_market_probabilities_and_filter():
    rows = []
    for i in range(12):
        rows.append(
            {
                "match_id": i,
                "participant1_name": "A",
                "participant2_name": "B" if i < 10 else "C",
                "participant1_games_won": 12,
                "participant2_games_won": 8,
                "participant1_sets_won": 2,
                "participant2_sets_won": 0,
                "participant1_odds": 2.0,
                "participant2_odds": 2.0,
            }
        )
    df = add_all_features(pd.DataFrame(rows))
    assert df.loc[0, "total_games"] == 20
    assert df.loc[0, "total_sets"] == 2
    assert df.loc[0, "games_per_set"] == 10
    assert df.loc[0, "p_market"] == 0.5
    filtered, counts, _, summary = filter_matches_by_player_count(df, 10)
    assert set(filtered["participant2_name"]) == {"B"}
    assert counts.set_index("player").loc["A", "match_count"] == 12
    assert summary.loc[0, "matches_after_filter"] == 10
