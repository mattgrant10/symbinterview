import pandas as pd

from tennis_quant.forecasting import forecast_after_2020, validate_forecast_leakage


def test_forecast_leakage_and_probability_bounds():
    rows = []
    dates = pd.date_range("2019-12-20", periods=16, freq="D")
    for i, d in enumerate(dates):
        rows.append(
            {
                "match_id": i + 1,
                "start_date": d,
                "participant1_name": "A" if i % 2 == 0 else "B",
                "participant2_name": "B" if i % 2 == 0 else "C",
                "is_participant1_winner": int(i % 3 != 0),
                "home_adv": 0,
                "participant1_games_won": 12,
                "participant2_games_won": 8 + (i % 3),
                "best_of": 3,
                "p_market": 0.55,
            }
        )
    forecasts, _, _ = forecast_after_2020(
        pd.DataFrame(rows),
        forecast_start_date="2020-01-01",
        max_dates=2,
        max_iter=30,
    )
    leakage = validate_forecast_leakage(forecasts)
    assert leakage.loc[0, "passed"]
    for col in ["p_model_a", "p_model_b", "p_model_c"]:
        assert forecasts[col].between(0, 1).all()


def test_same_day_and_future_appearances_cannot_qualify_a_player():
    # C first appears on the cutoff date, then plays again later that day.
    rows = []
    for i, (when, opponent) in enumerate([
        ("2019-12-30", "B"), ("2019-12-31", "B"),
        ("2020-01-01 09:00", "C"), ("2020-01-01 15:00", "C"),
        ("2020-01-02", "C"), ("2020-01-03", "C"),
    ]):
        rows.append(dict(
            start_date=pd.Timestamp(when), match_id=i, participant1_name="A",
            participant2_name=opponent, is_participant1_winner=i % 2,
            home_adv=0, participant1_games_won=10+i%2,
            participant2_games_won=11-i%2, best_of=3, p_market=0.5,
        ))
    forecasts, _, errors = forecast_after_2020(pd.DataFrame(rows), min_prior_matches=1)
    assert errors.empty
    assert forecasts.match_id.tolist() == [4, 5]
    assert forecasts.train_match_count.tolist() == [4, 5]
    assert not validate_forecast_leakage(forecasts.iloc[:0]).passed.item()
