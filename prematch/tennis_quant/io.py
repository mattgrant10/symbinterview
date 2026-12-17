from __future__ import annotations

from pathlib import Path

import pandas as pd

from tennis_quant.paths import RAW_MATCHES_PATH


def load_raw_matches(path: Path = RAW_MATCHES_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["start_date"])
    if "match_id" not in df.columns:
        df.insert(0, "match_id", range(1, len(df) + 1))
    return df


def save_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_csv(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=parse_dates)
