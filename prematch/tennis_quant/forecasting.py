from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tennis_quant.config import FORECAST_START_DATE
from tennis_quant.io import save_csv
from tennis_quant.models.game_binomial import fit_game_strength_model, predict_game_probabilities
from tennis_quant.models.match_conversion import match_win_probability_from_game_probability
from tennis_quant.models.match_logit import fit_match_strength_model, predict_match_probabilities


def _empty_forecast_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "match_id",
            "start_date",
            "forecast_date",
            "train_start_date",
            "train_end_date",
            "train_match_count",
            "participant1_name",
            "participant2_name",
            "is_participant1_winner",
            "home_adv",
            "p_model_a",
            "p_model_b",
            "p_model_c",
            "p_market",
            "forecast_status",
        ]
    )


def forecast_after_2020(
    df: pd.DataFrame,
    *,
    forecast_start_date: str = FORECAST_START_DATE,
    max_dates: int | None = None,
    resume: bool = False,
    forecasts_path: Path | None = None,
    max_iter: int = 150,
    min_prior_matches: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if min_prior_matches < 0:
        raise ValueError("min_prior_matches must be non-negative")
    data = df.copy()
    data["start_date"] = pd.to_datetime(data["start_date"]).dt.normalize()
    data = data.sort_values(["start_date", "match_id"]).reset_index(drop=True)
    start = pd.Timestamp(forecast_start_date)
    dates = sorted(data.loc[data["start_date"] >= start, "start_date"].dropna().unique())

    existing = _empty_forecast_frame()
    completed_dates: set[pd.Timestamp] = set()
    if resume and forecasts_path is not None and forecasts_path.exists():
        existing = pd.read_csv(forecasts_path, parse_dates=["start_date", "forecast_date", "train_end_date"])
        completed_dates = set(pd.to_datetime(existing["forecast_date"]).dropna().unique())

    dates = [pd.Timestamp(d) for d in dates if pd.Timestamp(d) not in completed_dates]
    if max_dates is not None:
        dates = dates[:max_dates]

    forecast_frames: list[pd.DataFrame] = []
    fit_rows: list[dict[str, object]] = []
    error_rows: list[dict[str, object]] = []

    for forecast_date in dates:
        train = data[data["start_date"] < forecast_date].copy()
        test = data[data["start_date"] == forecast_date].copy()
        if min_prior_matches:
            # The eligibility population is frozen at the start of the day.
            counts = pd.concat([train.participant1_name, train.participant2_name]).value_counts()
            eligible = counts.index[counts >= min_prior_matches]
            test = test.loc[test.participant1_name.isin(eligible) & test.participant2_name.isin(eligible)]
        if train.empty or test.empty:
            continue
        status = "ok"
        try:
            fit_a = fit_match_strength_model(train, include_home=False, fit_intercept=False, max_iter=max_iter)
            fit_b = fit_match_strength_model(train, include_home=True, fit_intercept=False, max_iter=max_iter)
            fit_c = fit_game_strength_model(train, max_iter=max_iter)
            p_a = predict_match_probabilities(fit_a, test)
            p_b = predict_match_probabilities(fit_b, test)
            p_game = predict_game_probabilities(fit_c, test)
            p_c = np.array(
                [
                    match_win_probability_from_game_probability(pg, int(best_of))
                    for pg, best_of in zip(p_game, test["best_of"])
                ]
            )
            fit_rows.extend(
                [
                    {
                        "forecast_date": forecast_date,
                        "model": "model_a",
                        "train_match_count": len(train),
                        "converged": fit_a.summary["converged"],
                        "log_likelihood": fit_a.summary["log_likelihood"],
                    },
                    {
                        "forecast_date": forecast_date,
                        "model": "model_b",
                        "train_match_count": len(train),
                        "converged": fit_b.summary["converged"],
                        "log_likelihood": fit_b.summary["log_likelihood"],
                    },
                    {
                        "forecast_date": forecast_date,
                        "model": "model_c",
                        "train_match_count": len(train),
                        "converged": fit_c.summary["converged"],
                        "log_likelihood": fit_c.summary["full_log_likelihood"],
                    },
                ]
            )
        except Exception as exc:  # noqa: BLE001 - diagnostics should preserve recoverable date failures
            status = "error"
            p_a = p_b = p_c = np.full(len(test), 0.5)
            error_rows.append(
                {
                    "forecast_date": forecast_date,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "test_row_count": len(test),
                    "train_match_count": len(train),
                }
            )

        frame = test[
            [
                "match_id",
                "start_date",
                "participant1_name",
                "participant2_name",
                "is_participant1_winner",
                "home_adv",
                "p_market",
            ]
        ].copy()
        frame["forecast_date"] = forecast_date
        frame["train_start_date"] = train["start_date"].min()
        frame["train_end_date"] = train["start_date"].max()
        frame["train_match_count"] = len(train)
        frame["p_model_a"] = np.clip(p_a, 1e-6, 1 - 1e-6)
        frame["p_model_b"] = np.clip(p_b, 1e-6, 1 - 1e-6)
        frame["p_model_c"] = np.clip(p_c, 1e-6, 1 - 1e-6)
        frame["forecast_status"] = status
        cols = _empty_forecast_frame().columns
        forecast_frames.append(frame[cols])

    frames = ([existing] if not existing.empty else []) + forecast_frames
    forecasts = pd.concat(frames, ignore_index=True) if frames else existing
    fit_summaries = pd.DataFrame(fit_rows)
    errors = pd.DataFrame(error_rows)
    return forecasts, fit_summaries, errors


def validate_forecast_leakage(forecasts: pd.DataFrame) -> pd.DataFrame:
    out = forecasts.copy()
    out["forecast_date"] = pd.to_datetime(out["forecast_date"])
    out["train_end_date"] = pd.to_datetime(out["train_end_date"])
    valid = out["train_end_date"] < out["forecast_date"]
    return pd.DataFrame(
        [
            {
                "check": "train_end_date < forecast_date",
                "passed": bool(len(valid) and valid.all()),
                "bad_count": int((~valid).sum()),
                "rows_checked": len(out),
            }
        ]
    )


def save_forecast_outputs(
    forecasts: pd.DataFrame,
    fit_summaries: pd.DataFrame,
    errors: pd.DataFrame,
    leakage: pd.DataFrame,
    forecasts_dir: Path,
    diagnostics_dir: Path,
) -> list[Path]:
    return [
        save_csv(forecasts, forecasts_dir / "forecasts_prior_only.csv"),
        save_csv(fit_summaries, diagnostics_dir / "forecast_fit_summaries_after_2020.csv"),
        save_csv(errors, diagnostics_dir / "forecast_errors_after_2020.csv"),
        save_csv(leakage, diagnostics_dir / "forecast_leakage_validation.csv"),
    ]
