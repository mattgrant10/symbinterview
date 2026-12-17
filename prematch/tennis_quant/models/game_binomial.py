from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln

from tennis_quant.io import save_csv
from tennis_quant.models.base import StrengthModelFit
from tennis_quant.models.match_logit import _components, _linear_predictor, _linear_predictor_from_arrays, _param_indices


def binomial_full_log_likelihood(y: np.ndarray, n: np.ndarray, p: np.ndarray) -> float:
    eps = 1e-12
    comb = gammaln(n + 1) - gammaln(y + 1) - gammaln(n - y + 1)
    return float(np.sum(comb + y * np.log(p + eps) + (n - y) * np.log(1 - p + eps)))


def fit_game_strength_model(df: pd.DataFrame, *, max_iter: int = 300) -> StrengthModelFit:
    players = sorted(pd.concat([df["participant1_name"], df["participant2_name"]]).astype(str).unique())
    player_to_comp, comp_summary = _components(df)
    references = set(comp_summary["reference_player"])
    free_players = [p for p in players if p not in references]
    free_index = {p: i for i, p in enumerate(free_players)}
    y = df["participant1_games_won"].to_numpy(float)
    n = (df["participant1_games_won"] + df["participant2_games_won"]).to_numpy(float)
    p1_idx, p2_idx = _param_indices(df, free_index)
    home_adv = np.zeros(len(df), dtype=float)

    def objective(values: np.ndarray) -> tuple[float, np.ndarray]:
        eta = _linear_predictor_from_arrays(
            values, p1_idx, p2_idx, home_adv, len(free_index), include_home=False, fit_intercept=False
        )
        p = expit(eta)
        eps = 1e-12
        nll = -np.sum(y * np.log(p + eps) + (n - y) * np.log(1 - p + eps))
        err = n * p - y
        grad = np.zeros_like(values)
        p1_mask = p1_idx >= 0
        p2_mask = p2_idx >= 0
        np.add.at(grad, p1_idx[p1_mask], err[p1_mask])
        np.add.at(grad, p2_idx[p2_mask], -err[p2_mask])
        return nll, grad

    result = minimize(
        lambda v: objective(v)[0],
        np.zeros(len(free_players)),
        jac=lambda v: objective(v)[1],
        method="L-BFGS-B",
        options={"maxiter": max_iter},
    )
    values = result.x
    raw_strengths = {p: 0.0 for p in players}
    for p, idx in free_index.items():
        raw_strengths[p] = float(values[idx])
    rows = []
    for comp, members in pd.Series(player_to_comp).groupby(pd.Series(player_to_comp)):
        names = list(members.index)
        center = float(np.mean([raw_strengths[p] for p in names]))
        for p in names:
            rows.append({"player": p, "component": int(comp), "strength": raw_strengths[p] - center})
    strengths = pd.DataFrame(rows).sort_values("strength", ascending=False)
    p = expit(_linear_predictor(values, df, free_index, include_home=False, fit_intercept=False))
    kernel_ll = float(np.sum(y * np.log(p + 1e-12) + (n - y) * np.log(1 - p + 1e-12)))
    full_ll = binomial_full_log_likelihood(y, n, p)
    k = len(free_players)
    summary = {
        "converged": bool(result.success),
        "optimizer_message": str(result.message),
        "n_obs": int(len(df)),
        "total_games_modelled": int(n.sum()),
        "n_players": int(len(players)),
        "n_components": int(len(comp_summary)),
        "n_free_params": int(k),
        "full_log_likelihood": full_ll,
        "kernel_log_likelihood": kernel_ll,
        "negative_kernel_log_likelihood": -kernel_ll,
        "aic": 2 * k - 2 * full_ll,
        "bic": np.log(max(len(df), 1)) * k - 2 * full_ll,
        "beta": 0.0,
        "gamma": 0.0,
    }
    return StrengthModelFit(
        model_name="model_c",
        include_home=False,
        fit_intercept=False,
        strengths=strengths,
        summary=summary,
        parameters=pd.DataFrame([{"parameter": "game_strength_difference", "value": "player_i-player_j"}]),
        component_summary=comp_summary,
    )


def predict_game_probabilities(fit: StrengthModelFit, df: pd.DataFrame, *, default_strength: float = 0.0) -> np.ndarray:
    strength = fit.strength_map()
    eta = (
        df["participant1_name"].map(strength).fillna(default_strength).to_numpy(float)
        - df["participant2_name"].map(strength).fillna(default_strength).to_numpy(float)
    )
    return np.clip(expit(eta), 1e-6, 1 - 1e-6)


def save_game_strength_fit(fit: StrengthModelFit, tables_dir: Path, figures_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    import seaborn as sns

    written = [
        save_csv(pd.DataFrame([fit.summary]), tables_dir / "model_c_summary.csv"),
        save_csv(fit.parameters, tables_dir / "model_c_parameters.csv"),
        save_csv(fit.strengths, tables_dir / "model_c_player_strengths.csv"),
    ]
    plt.figure(figsize=(8, 5))
    sns.histplot(fit.strengths["strength"], bins=40, kde=True)
    plt.xlabel("Player game strength")
    plt.tight_layout()
    path = figures_dir / "model_c_strength_distribution.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
    written.append(path)
    return written
