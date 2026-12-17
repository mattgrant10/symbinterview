import numpy as np
import pandas as pd

from tennis_quant.models.match_logit import fit_match_strength_model, predict_match_probabilities


def _matches():
    return pd.DataFrame(
        {
            "participant1_name": ["A", "A", "A", "B", "A", "B"],
            "participant2_name": ["B", "B", "C", "C", "C", "C"],
            "is_participant1_winner": [1, 1, 1, 1, 0, 1],
            "home_adv": [0, 1, 0, 0, -1, 1],
        }
    )


def test_model_a_b_fit_and_probability_bounds():
    df = _matches()
    fit_a = fit_match_strength_model(df, include_home=False, max_iter=50)
    fit_b = fit_match_strength_model(df, include_home=True, max_iter=50)
    p_a = predict_match_probabilities(fit_a, df)
    p_b = predict_match_probabilities(fit_b, df)
    assert fit_a.summary["n_obs"] == len(df)
    assert fit_b.parameters["parameter"].str.contains("gamma_home_adv").any()
    assert np.all((p_a > 0) & (p_a < 1))
    assert np.all((p_b > 0) & (p_b < 1))
