from __future__ import annotations

import pandas as pd


REQUIRED_RAW_COLUMNS = [
    "start_date",
    "tournament_name",
    "surface",
    "best_of",
    "round_name",
    "participant1_name",
    "participant2_name",
    "participant1_games_won",
    "participant2_games_won",
    "participant1_sets_won",
    "participant2_sets_won",
    "participant1_is_home",
    "participant2_is_home",
    "participant1_odds",
    "participant2_odds",
]


def issues_to_frame(issues: list[dict[str, object]]) -> pd.DataFrame:
    cols = ["severity", "column", "issue", "count", "example"]
    return pd.DataFrame(issues, columns=cols) if issues else pd.DataFrame(columns=cols)


def summarize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "null_count": [int(df[c].isna().sum()) for c in df.columns],
            "null_pct": [float(df[c].isna().mean()) for c in df.columns],
            "n_unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )


def summarize_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    subset = [c for c in REQUIRED_RAW_COLUMNS if c in df.columns]
    dupes = int(df.duplicated(subset=subset).sum()) if subset else 0
    return pd.DataFrame(
        [
            {
                "rows": len(df),
                "columns": len(df.columns),
                "duplicate_rows_required_columns": dupes,
            }
        ]
    )


def validate_raw_schema(df: pd.DataFrame) -> pd.DataFrame:
    issues: list[dict[str, object]] = []
    for col in REQUIRED_RAW_COLUMNS:
        if col not in df.columns:
            issues.append(
                {"severity": "error", "column": col, "issue": "missing required column", "count": 1}
            )

    for col in ["participant1_is_home", "participant2_is_home"]:
        if col in df.columns:
            bad = ~df[col].isin([0, 1])
            if bad.any():
                issues.append(
                    {
                        "severity": "error",
                        "column": col,
                        "issue": "home flag must be 0 or 1",
                        "count": int(bad.sum()),
                        "example": df.loc[bad, col].iloc[0],
                    }
                )

    for col in ["participant1_odds", "participant2_odds"]:
        if col in df.columns:
            bad = df[col].isna() | (df[col] <= 0)
            if bad.any():
                issues.append(
                    {
                        "severity": "error",
                        "column": col,
                        "issue": "odds must be positive",
                        "count": int(bad.sum()),
                        "example": df.loc[bad, col].iloc[0],
                    }
                )

    for col in [
        "participant1_games_won",
        "participant2_games_won",
        "participant1_sets_won",
        "participant2_sets_won",
    ]:
        if col in df.columns:
            bad = df[col].isna() | (df[col] < 0)
            if bad.any():
                issues.append(
                    {
                        "severity": "error",
                        "column": col,
                        "issue": "score fields must be non-negative",
                        "count": int(bad.sum()),
                    }
                )
    return issues_to_frame(issues)
