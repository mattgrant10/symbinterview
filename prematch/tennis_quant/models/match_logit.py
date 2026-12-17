from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from tennis_quant.io import save_csv
from tennis_quant.models.base import StrengthModelFit


class _DSU:
    def __init__(self, items: list[str]):
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _components(df: pd.DataFrame) -> tuple[dict[str, int], pd.DataFrame]:
    players = sorted(pd.concat([df["participant1_name"], df["participant2_name"]]).astype(str).unique())
    dsu = _DSU(players)
    for a, b in zip(df["participant1_name"].astype(str), df["participant2_name"].astype(str)):
        dsu.union(a, b)
    roots: dict[str, list[str]] = {}
    for p in players:
        roots.setdefault(dsu.find(p), []).append(p)
    comp_rows = []
    player_to_comp = {}
    for i, members in enumerate(sorted(roots.values(), key=lambda x: (-len(x), x[0]))):
        for p in members:
            player_to_comp[p] = i
        comp_rows.append(
            {
                "component": i,
                "n_players": len(members),
                "reference_player": sorted(members)[0],
                "players_sample": ", ".join(sorted(members)[:8]),
            }
        )
    return player_to_comp, pd.DataFrame(comp_rows)


def _design(df: pd.DataFrame):
    players = sorted(pd.concat([df["participant1_name"], df["participant2_name"]]).astype(str).unique())
    player_to_comp, comp_summary = _components(df)
    references = set(comp_summary["reference_player"])
    free_players = [p for p in players if p not in references]
    free_index = {p: i for i, p in enumerate(free_players)}
    return players, free_players, free_index, player_to_comp, comp_summary


def _param_indices(df: pd.DataFrame, free_index: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    p1 = df["participant1_name"].map(free_index).fillna(-1).to_numpy(int)
    p2 = df["participant2_name"].map(free_index).fillna(-1).to_numpy(int)
    return p1, p2


def _linear_predictor(values: np.ndarray, df: pd.DataFrame, free_index: dict[str, int], include_home: bool, fit_intercept: bool) -> np.ndarray:
    p1_idx, p2_idx = _param_indices(df, free_index)
    return _linear_predictor_from_arrays(
        values,
        p1_idx,
        p2_idx,
        df["home_adv"].to_numpy(float) if "home_adv" in df.columns else np.zeros(len(df)),
        len(free_index),
        include_home,
        fit_intercept,
    )


def _linear_predictor_from_arrays(
    values: np.ndarray,
    p1_idx: np.ndarray,
    p2_idx: np.ndarray,
    home_adv: np.ndarray,
    n_free: int,
    include_home: bool,
    fit_intercept: bool,
) -> np.ndarray:
    eta = np.zeros(len(p1_idx), dtype=float)
    p1_mask = p1_idx >= 0
    p2_mask = p2_idx >= 0
    eta[p1_mask] += values[p1_idx[p1_mask]]
    eta[p2_mask] -= values[p2_idx[p2_mask]]
    offset = n_free
    if include_home:
        eta += values[offset] * home_adv
        offset += 1
    if fit_intercept:
        eta += values[offset]
    return eta


def fit_match_strength_model(
    df: pd.DataFrame,
    *,
    include_home: bool = False,
    fit_intercept: bool = False,
    max_iter: int = 300,
) -> StrengthModelFit:
    players, free_players, free_index, player_to_comp, comp_summary = _design(df)
    y = df["is_participant1_winner"].to_numpy(float)
    n_params = len(free_players) + int(include_home) + int(fit_intercept)
    p1_idx, p2_idx = _param_indices(df, free_index)
    home_adv = df["home_adv"].to_numpy(float)

    def objective(values: np.ndarray) -> tuple[float, np.ndarray]:
        eta = _linear_predictor_from_arrays(
            values, p1_idx, p2_idx, home_adv, len(free_index), include_home, fit_intercept
        )
        p = expit(eta)
        eps = 1e-12
        nll = -np.sum(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        err = p - y
        grad = np.zeros_like(values)
        p1_mask = p1_idx >= 0
        p2_mask = p2_idx >= 0
        np.add.at(grad, p1_idx[p1_mask], err[p1_mask])
        np.add.at(grad, p2_idx[p2_mask], -err[p2_mask])
        offset = len(free_index)
        if include_home:
            grad[offset] = np.sum(err * df["home_adv"].to_numpy(float))
            offset += 1
        if fit_intercept:
            grad[offset] = np.sum(err)
        return nll, grad

    result = minimize(
        lambda v: objective(v)[0],
        np.zeros(n_params),
        jac=lambda v: objective(v)[1],
        method="L-BFGS-B",
        options={"maxiter": max_iter},
    )
    values = result.x
    raw_strengths = {p: 0.0 for p in players}
    for p, idx in free_index.items():
        raw_strengths[p] = float(values[idx])
    strength_rows = []
    for comp, members in pd.Series(player_to_comp).groupby(pd.Series(player_to_comp)):
        names = list(members.index)
        center = float(np.mean([raw_strengths[p] for p in names]))
        for p in names:
            strength_rows.append(
                {"player": p, "component": int(comp), "strength": raw_strengths[p] - center}
            )
    strengths = pd.DataFrame(strength_rows).sort_values("strength", ascending=False)
    offset = len(free_index)
    gamma = float(values[offset]) if include_home else 0.0
    offset += int(include_home)
    beta = float(values[offset]) if fit_intercept else 0.0
    eta = _linear_predictor(values, df, free_index, include_home, fit_intercept)
    p = expit(eta)
    eps = 1e-12
    ll = float(np.sum(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
    summary = {
        "converged": bool(result.success),
        "optimizer_message": str(result.message),
        "n_obs": int(len(df)),
        "n_players": int(len(players)),
        "n_components": int(len(comp_summary)),
        "n_free_params": int(n_params),
        "log_likelihood": ll,
        "negative_log_likelihood": -ll,
        "aic": 2 * n_params - 2 * ll,
        "bic": np.log(max(len(df), 1)) * n_params - 2 * ll,
        "beta": beta,
        "gamma": gamma,
    }
    param_rows = [{"parameter": "beta_intercept", "value": beta}]
    if include_home:
        param_rows.extend(
            [
                {"parameter": "gamma_home_adv", "value": gamma},
                {"parameter": "exp_gamma_home_adv", "value": float(np.exp(gamma))},
            ]
        )
    return StrengthModelFit(
        model_name="model_b" if include_home else "model_a",
        include_home=include_home,
        fit_intercept=fit_intercept,
        strengths=strengths,
        summary=summary,
        parameters=pd.DataFrame(param_rows),
        component_summary=comp_summary,
    )


def predict_match_probabilities(
    fit: StrengthModelFit,
    df: pd.DataFrame,
    *,
    default_strength: float = 0.0,
) -> np.ndarray:
    strength = fit.strength_map()
    eta = (
        df["participant1_name"].map(strength).fillna(default_strength).to_numpy(float)
        - df["participant2_name"].map(strength).fillna(default_strength).to_numpy(float)
    )
    gamma = float(fit.summary.get("gamma", 0.0))
    beta = float(fit.summary.get("beta", 0.0))
    if fit.include_home:
        eta += gamma * df["home_adv"].to_numpy(float)
    if fit.fit_intercept:
        eta += beta
    return np.clip(expit(eta), 1e-6, 1 - 1e-6)


def save_match_strength_fit(fit: StrengthModelFit, tables_dir: Path, figures_dir: Path, diagnostics_dir: Path, prefix: str) -> list[Path]:
    import matplotlib.pyplot as plt
    import seaborn as sns

    written = [
        save_csv(pd.DataFrame([fit.summary]), tables_dir / f"{prefix}_summary.csv"),
        save_csv(fit.parameters, tables_dir / f"{prefix}_parameters.csv"),
        save_csv(fit.strengths, tables_dir / f"{prefix}_player_strengths.csv"),
    ]
    if prefix == "model_a":
        written.append(save_csv(fit.component_summary, diagnostics_dir / "player_graph_component_summary.csv"))
    plt.figure(figsize=(8, 5))
    sns.histplot(fit.strengths["strength"], bins=40, kde=True)
    plt.xlabel("Player strength")
    plt.tight_layout()
    path = figures_dir / f"{prefix}_strength_distribution.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
    written.append(path)
    return written
