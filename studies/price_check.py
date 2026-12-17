"""Post-break pricing sensitivity on the US Open men's draw with recorded pre-match bookmaker odds.

The pre-match price is a strength covariate, never a post-break entry price.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
PACKED = ROOT / "data/price_check"


def letters(text):
    s = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in s if c.isalpha() and not unicodedata.combining(c))


def short_key(name):
    parts = str(name).strip().rsplit(" ", 1)
    if len(parts) != 2:
        return None
    surname, initials = parts
    if not re.fullmatch(r"(?:[A-Za-zÀ-ž]\.)+", initials):
        return None
    return letters(surname), letters(initials)[0]


def full_keys(name):
    words = str(name).split()
    if len(words) < 2:
        return set()
    return {
        (letters("".join(words[i:])), letters(words[0])[0])
        for i in range(1, len(words))
        if letters(words[0])
    }


def build_pairs(raw_dir, pbp_dir, destination=PACKED):
    # Reconstruct known-at-start player mapping without looking at scores or winners.
    destination.mkdir(exist_ok=True, parents=True)
    pairs, audit = [], []
    for path in sorted(raw_dir.glob("Odds_usopen_*.csv")):
        year = int(path.stem.split("_")[-1])
        odds = pd.read_csv(path, encoding="latin-1").dropna(subset=["Winner", "Loser"])
        roster = pd.read_csv(
            pbp_dir / f"{year}-usopen-matches.csv", keep_default_na=False
        )
        roster = roster[roster.match_num.astype(str).str.startswith("1")]
        by_short = defaultdict(set)
        for name in set(roster.player1) | set(roster.player2):
            for key in full_keys(name):
                by_short[key].add(name)
        lookup = defaultdict(list)
        for row in roster.itertuples():
            lookup[frozenset([row.player1, row.player2])].append(row.match_id)
        n = 0
        for row in odds.itertuples():
            # Price follows its player. Sort immediately; never expose source winner slot.
            supplied = [(row.Winner, row.B365W), (row.Loser, row.B365L)]
            mapped = []
            for short, price in supplied:
                candidates = by_short.get(short_key(short), set())
                if (
                    len(candidates) != 1
                    or pd.isna(price)
                    or not np.isfinite(price)
                    or price <= 1
                ):
                    break
                mapped.append((next(iter(candidates)), float(price)))
            if len(mapped) != 2:
                continue
            ids = lookup[frozenset([mapped[0][0], mapped[1][0]])]
            if len(ids) != 1:
                continue
            (a, oa), (b, ob) = sorted(mapped)
            # The frozen input contains normalised two-runner probabilities only.
            pairs.append((ids[0], a, b, (1 / oa) / (1 / oa + 1 / ob)))
            n += 1
        audit.append(
            (
                path.name,
                hashlib.sha256(path.read_bytes()).hexdigest(),
                year,
                len(odds),
                len(roster),
                n,
            )
        )
    data = pd.DataFrame(pairs, columns=["match_id", "player_a", "player_b", "p_a_pre"])
    if data.empty or data.duplicated("match_id").any():
        raise ValueError("The mapping did not produce distinct matches.")
    data.sort_values("match_id").to_csv(
        destination / "pre_match_strength.csv", index=False
    )
    pd.DataFrame(
        audit,
        columns=[
            "source",
            "sha256",
            "year",
            "odds_rows",
            "point_feed_matches",
            "unique_pairs",
        ],
    ).to_csv(destination / "source_audit.csv", index=False)


def label(name):
    return " ".join(str(name).casefold().split())


def paired_bootstrap(frame):
    blocks = frame.groupby("match_id").delta.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(2719)
    boot = []
    for _ in range(25):
        ix = rng.integers(0, len(blocks), size=(100, len(blocks)))
        s = blocks[ix].sum(axis=1)
        boot.extend(s[:, 0] / s[:, 1])
    return np.quantile(boot, [0.025, 0.975])


def logloss(p, y):
    return -np.where(y == 1, np.log(p), np.log1p(-p))


def evaluate(events, odds):
    merged = events.merge(odds, on="match_id", how="inner", validate="many_to_one")
    names = merged.breaker.map(label)
    a = names.eq(merged.player_a.map(label))
    b = names.eq(merged.player_b.map(label))
    merged = merged[a | b].copy()
    merged["q_pre"] = np.where(a.loc[merged.index], merged.p_a_pre, 1 - merged.p_a_pre)
    merged["season"] = merged.match_id.str[:4].astype(int)
    merged["s_base"] = logit(merged.p_match_base.clip(1e-6, 1 - 1e-6))
    merged["s_pre"] = logit(merged.q_pre.clip(1e-6, 1 - 1e-6))
    merged["path_adjustment"] = (
        logit(merged.p_match_path.clip(1e-6, 1 - 1e-6)) - merged.s_base
    )
    predictors = ["s_base", "s_pre"]
    merged = merged.dropna(subset=[*predictors, "path_adjustment", "y_match"])
    frames = []
    for year in [2022, 2023, 2024]:
        train = merged[merged.season < year]
        test = merged[merged.season == year].copy()
        if train.match_id.nunique() < 30 or test.empty:
            raise ValueError(f"Insufficient matched historical/test events for {year}")
        model = LogisticRegression(max_iter=500, C=1).fit(
            train[predictors], train.y_match
        )
        s = model.decision_function(test[predictors])
        test["anchored_base"] = expit(s)
        test["anchored_path"] = expit(s + test.path_adjustment)
        test["base_loss"] = logloss(test.anchored_base, test.y_match)
        test["path_loss"] = logloss(test.anchored_path, test.y_match)
        test["delta"] = test.path_loss - test.base_loss
        frames.append(test)
    test = pd.concat(frames, ignore_index=True)
    rows = []
    for tag, group in [("pooled", test), *test.groupby("season")]:
        lo, hi = paired_bootstrap(group)
        rows.append(
            {
                "sample": tag,
                "matches": group.match_id.nunique(),
                "breaks": len(group),
                "base_log_loss": group.base_loss.mean(),
                "path_log_loss": group.path_loss.mean(),
                "delta_path_minus_base": group.delta.mean(),
                "low_95": lo,
                "high_95": hi,
            }
        )
    return test[
        [
            "match_id",
            "set_no",
            "game_no",
            "breaker",
            "season",
            "y_match",
            "q_pre",
            "anchored_base",
            "anchored_path",
            "delta",
        ]
    ], pd.DataFrame(rows)


def price_thresholds(events, commission=0.02, hurdle=0.02):
    """Limit prices for one unit of risk. These are model outputs, not observed odds."""
    f = events.loc[
        events.year.between(2022, 2024),
        [
            "match_id",
            "set_no",
            "game_no",
            "breaker",
            "break_type",
            "p_match_base",
            "p_match_path",
        ],
    ].copy()
    for model in ["base", "path"]:
        p = f["p_match_" + model]
        if not p.between(0, 1, inclusive="neither").all():
            raise ValueError(
                "A valid open-match probability must be strictly inside (0,1)."
            )
        f["min_back_" + model] = 1 + (1 - p + hurdle) / (p * (1 - commission))
        f["max_lay_" + model] = 1 + (1 - p) * (1 - commission) / (p + hurdle)
    f["move_pp"] = 100 * (f.p_match_path - f.p_match_base)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-odds", type=Path)
    ap.add_argument("--pbp", type=Path)
    ap.add_argument("--forecasts", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results/price_check")
    args = ap.parse_args()
    if args.raw_odds:
        if not args.pbp:
            ap.error("--raw-odds requires --pbp")
        build_pairs(args.raw_odds, args.pbp)
    if args.forecasts:
        forecasts = pd.read_csv(args.forecasts)
        thresholds = price_thresholds(forecasts)
        events, scores = evaluate(
            forecasts, pd.read_csv(PACKED / "pre_match_strength.csv")
        )
        args.out.mkdir(parents=True, exist_ok=True)
        events.to_csv(
            args.out / "event_scores.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        scores.to_csv(args.out / "comparison.csv", index=False)
        thresholds.to_csv(
            args.out / "model_price_thresholds.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        thresholds.groupby("break_type")["move_pp"].agg(
            ["size", "mean", "median", lambda x: x.abs().median()]
        ).set_axis(
            ["events", "mean_move_pp", "median_move_pp", "median_abs_move_pp"], axis=1
        ).to_csv(args.out / "revisions.csv")
        print(scores.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    elif not args.raw_odds:
        ap.error("provide --forecasts or --raw-odds and --pbp")


if __name__ == "__main__":
    main()
