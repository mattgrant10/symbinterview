import numpy as np
import pandas as pd

from tennis_quant.models.game_binomial import (
    binomial_full_log_likelihood,
    fit_game_strength_model,
    predict_game_probabilities,
)


def test_binomial_likelihood_and_game_model_fit():
    y = np.array([1])
    n = np.array([2])
    p = np.array([0.5])
    assert np.isclose(binomial_full_log_likelihood(y, n, p), np.log(0.5))
    df = pd.DataFrame(
        {
            "participant1_name": ["A", "A", "B", "A"],
            "participant2_name": ["B", "C", "C", "C"],
            "participant1_games_won": [12, 13, 11, 10],
            "participant2_games_won": [6, 8, 9, 12],
        }
    )
    fit = fit_game_strength_model(df, max_iter=50)
    probs = predict_game_probabilities(fit, df)
    assert fit.summary["total_games_modelled"] == 81
    assert np.all((probs > 0) & (probs < 1))
