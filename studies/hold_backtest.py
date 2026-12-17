"""Pre-game service-hold forecasts on Sackmann Grand Slam singles point files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import unicodedata
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SURFACES = {
    "ausopen": "hard",
    "usopen": "hard",
    "frenchopen": "clay",
    "wimbledon": "grass",
}
KEY = ["match_id", "set_no", "game_no"]
CONTEXT = ["tour", "surface"]
PRE = ["prior_hold", "server_rate", "receiver_concede_rate"]
LIVE = PRE + ["live_point_delta"]
MODELS = ["prior_hold", "historical", "live"]
FIRST_TRAIN = 2012
FIRST_VALIDATION = 2019
FIRST_TEST = 2022
LAST_YEAR = 2024
COMMISSION = 0.02
EDGE = 0.02
SEED = 2607


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def is_tiebreak(slam, year, tour, set_no, game_no):
    deciding = set_no == (5 if tour == "men" else 3)
    if deciding:
        if slam == "frenchopen" and year < 2022 or slam == "ausopen" and year < 2019:
            return False
        if slam == "wimbledon" and year < 2022:
            return year >= 2019 and game_no == 25
    return game_no == 13


def player_key(name, match_id, side):
    name = " ".join(unicodedata.normalize("NFC", name).casefold().split())
    # Avoid linking initials-only feeds or unknown names to the wrong person.
    if not name or len(name.split()[0].rstrip(".")) == 1:
        return f"anonymous/{match_id}/{side}"
    return name


def annotation(r):
    return (
        r["PointWinner"] in ("", "0")
        and r["PointServer"] in ("", "0")
        and (r["PointNumber"] in ("0", "0X", "0Y") or r["PointNumber"].endswith("D"))
    )


def opening_server(rows, previous_point):
    """Read only the first non-marker. The scheduled server is known at 0–0."""
    opener = next((r for r in rows if not annotation(r)), None)
    if opener is None or opener["PointServer"] not in ("1", "2"):
        return None
    if opener["PointNumber"] != str(previous_point + 1):
        return None
    return int(opener["PointServer"])


def decode_game(rows, previous_point):
    """Validate a regular advantage game in feed order. Return result or audit reason."""
    points = [r for r in rows if not annotation(r)]
    if not points:
        return None, "no_points"
    if any(
        r["PointWinner"] not in ("1", "2")
        or r["PointServer"] not in ("1", "2")
        or not r["PointNumber"].isascii()
        or not r["PointNumber"].isdigit()
        for r in points
    ):
        return None, "invalid_point"
    ids = [int(r["PointNumber"]) for r in points]
    if ids[0] != previous_point + 1 or ids != list(range(ids[0], ids[0] + len(ids))):
        return None, "point_gap_or_duplicate"
    server = int(points[0]["PointServer"])
    wins = [0, 0]
    for index, r in enumerate(points):
        if int(r["PointServer"]) != server:
            return None, "server_change"
        winner = int(r["PointWinner"])
        wins[winner - 1] += 1
        finished = max(wins) >= 4 and abs(wins[0] - wins[1]) >= 2
        if finished != (index == len(points) - 1):
            return None, "incomplete_or_extra_points"
        declared = r["GameWinner"].strip()
        if declared not in ("", "0") and (not finished or declared != str(winner)):
            return None, "conflicting_winner"
    return (server, int(winner == server), wins[server - 1], sum(wins)), "eligible"


def read_games(data_dir):
    games, audits, sources = [], [], []
    seen_matches = set()
    for path in sorted(data_dir.glob("????-*-points.csv")):
        year_text, slam, _ = path.name.split("-")
        year = int(year_text)
        if slam not in SURFACES or not 2011 <= year <= LAST_YEAR:
            continue
        meta_path = path.with_name(f"{year}-{slam}-matches.csv")
        sources.extend(
            {"file": f.name, "bytes": f.stat().st_size, "sha256": file_hash(f)}
            for f in (path, meta_path)
        )
        with meta_path.open(encoding="utf-8-sig", newline="") as f:
            meta = {}
            for r in csv.DictReader(f):
                mid = r["match_id"]
                if mid in meta:
                    raise ValueError(f"Duplicate match metadata: {mid}")
                meta[mid] = r
        counts = Counter()
        # Recent Australian and French feeds number games cumulatively across sets.
        cumulative = slam in ("ausopen", "frenchopen") and year >= 2018
        with path.open(encoding="utf-8-sig", newline="") as f:
            for mid, match_rows in groupby(csv.DictReader(f), lambda r: r["match_id"]):
                quarantined = mid in seen_matches
                counts["source_matches"] += int(not quarantined)
                seen_matches.add(mid)
                record = meta.get(mid, {})
                tour = {"1": "men", "M": "men", "2": "women", "W": "women"}.get(
                    record.get("match_num", "")[:1]
                )
                people = [
                    player_key(record.get(k, ""), mid, i)
                    for i, k in enumerate(("player1", "player2"), 1)
                ]
                previous_point = previous_set = previous_raw = set_offset = 0
                for (set_text, game_text), group in groupby(
                    match_rows, lambda r: (r["SetNo"], r["GameNo"])
                ):
                    rows = list(group)
                    counts["source_rows"] += len(rows)
                    counts["source_groups"] += 1
                    if not tour or not set_text.isdigit() or not game_text.isdigit():
                        counts["missing_metadata_or_key"] += 1
                        continue
                    set_no, raw = int(set_text), int(game_text)
                    if set_no < 1 or raw < 1:
                        counts["missing_metadata_or_key"] += 1
                        continue
                    if (
                        set_no < previous_set
                        or set_no == previous_set
                        and raw <= previous_raw
                    ):
                        quarantined = True
                    if quarantined:
                        counts["nonchronological_suffix"] += 1
                        continue
                    if set_no != previous_set and cumulative:
                        set_offset = previous_raw
                    game_no = raw - set_offset
                    if game_no < 1:
                        raise ValueError(f"Invalid game offset: {mid}")
                    if is_tiebreak(slam, year, tour, set_no, game_no):
                        result, reason = None, "tiebreak"
                    else:
                        result, reason = decode_game(rows, previous_point)
                    counts[reason] += 1
                    server = (
                        None
                        if reason == "tiebreak"
                        else opening_server(rows, previous_point)
                    )
                    if server is not None:
                        # A decision exists even if a retirement, corrupted suffix or missing
                        # settlement later prevents us from evaluating the forecast.
                        held, won, total = (
                            result[1:] if result is not None else (np.nan, 0, 0)
                        )
                        games.append(
                            (
                                year,
                                slam,
                                SURFACES[slam],
                                tour,
                                mid,
                                set_no,
                                game_no,
                                people[server - 1],
                                people[2 - server],
                                held,
                                won,
                                total,
                            )
                        )
                        counts["forecastable_opener"] += 1
                    numbered = [
                        int(r["PointNumber"])
                        for r in rows
                        if r["PointNumber"].isascii()
                        and r["PointNumber"].isdigit()
                        and r["PointWinner"] in ("1", "2")
                    ]
                    if numbered:
                        previous_point = max(previous_point, max(numbered))
                    previous_set, previous_raw = set_no, raw
        audits.append({"year": year, "slam": slam, **counts})
    if not games:
        raise ValueError(
            "No eligible games. Supply the folder containing YYYY-slam-points.csv and matches.csv."
        )
    frame = pd.DataFrame(
        games,
        columns=[
            "year",
            "slam",
            "surface",
            "tour",
            *KEY,
            "server",
            "receiver",
            "held",
            "serve_points_won",
            "points",
        ],
    )
    if frame.duplicated(KEY).any():
        raise ValueError("Game identifiers are not unique.")
    return frame, pd.DataFrame(audits).fillna(0), sources


def season_features(games):
    """Population/player priors use strictly earlier seasons; live state uses completed games."""
    g = games.sort_values(["year", *KEY], kind="stable").reset_index(drop=True).copy()
    out = []
    for year in sorted(g.year.unique()):
        if year < FIRST_TRAIN:
            continue
        past = g[g.year < year]
        cur = g[g.year == year].copy()
        # Smooth the context mean against a tour-wide historical estimate.
        tour = past.groupby("tour").agg(
            h=("held", "sum"),
            n=("held", "count"),
            w=("serve_points_won", "sum"),
            pts=("points", "sum"),
        )
        ctx = past.groupby(CONTEXT).agg(
            h=("held", "sum"),
            n=("held", "count"),
            w=("serve_points_won", "sum"),
            pts=("points", "sum"),
        )
        cur = cur.join(tour.add_prefix("tour_"), on="tour").join(
            ctx.add_prefix("ctx_"), on=CONTEXT
        )
        if cur.tour_n.isna().any():
            raise ValueError(f"Missing tour warm-up history in {year}")
        base = cur.tour_h / cur.tour_n
        cur["prior_hold"] = (cur.ctx_h.fillna(0) + 100 * base) / (
            cur.ctx_n.fillna(0) + 100
        )
        q = (cur.ctx_w.fillna(0) + 600 * cur.tour_w / cur.tour_pts) / (
            cur.ctx_pts.fillna(0) + 600
        )
        historical_points = []
        for side, field in [
            ("server", "server_rate"),
            ("receiver", "receiver_concede_rate"),
        ]:
            # Both quantities are expressed in the current server's direction.
            rates = past.groupby([*CONTEXT, side]).agg(
                h=("held", "sum"),
                n=("held", "count"),
                w=("serve_points_won", "sum"),
                pts=("points", "sum"),
            )
            joined = cur[[*CONTEXT, side]].join(rates, on=[*CONTEXT, side])
            cur[field] = (joined.h.fillna(0) + 40 * cur.prior_hold) / (
                joined.n.fillna(0) + 40
            )
            historical_points.append(
                (joined.w.fillna(0) + 240 * q) / (joined.pts.fillna(0) + 240)
            )
        exp_points = (historical_points[0] + historical_points[1] - q).clip(0.05, 0.95)
        group = cur.groupby(["match_id", "server"], sort=False)
        cur["prior_match_points"] = group.points.cumsum() - cur.points
        wins = group.serve_points_won.cumsum() - cur.serve_points_won
        # Same-match server vs this returner. Zero at that server's first game.
        cur["live_point_delta"] = (wins - exp_points * cur.prior_match_points) / (
            24 + cur.prior_match_points
        )
        out.append(
            cur[
                [
                    "year",
                    "slam",
                    *CONTEXT,
                    *KEY,
                    "server",
                    "receiver",
                    "held",
                    "prior_match_points",
                    *LIVE,
                ]
            ]
        )
    if not out:
        raise ValueError("No seasons after the warm-up.")
    return pd.concat(out, ignore_index=True)


def predict_fold(features, year):
    train, test = features[features.year < year], features[features.year == year].copy()
    if train.empty or test.empty:
        raise ValueError(f"Missing training or scoring data for {year}")
    train = train.dropna(subset=["held"])
    for target, cols in [("historical", PRE), ("live", LIVE)]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=300))
        model.fit(train[cols], train.held)
        test[target] = model.predict_proba(test[cols])[:, 1]
    test["fair_hold_odds"] = 1 / test.live
    test["min_back_odds"] = 1 + (1 + EDGE - test.live) / (test.live * (1 - COMMISSION))
    return test


def point_loss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.where(y == 1, np.log(p), np.log1p(-p))


def metrics(frame):
    out = []
    for name in MODELS:
        p, y = frame[name], frame.held
        out.append(
            {
                "model": name,
                "games": len(y),
                "matches": frame.match_id.nunique(),
                "hold_rate": y.mean(),
                "mean_forecast": p.mean(),
                "log_loss": point_loss(p, y).mean(),
                "brier": ((p - y) ** 2).mean(),
            }
        )
    return out


def paired_interval(frame, baseline, reps=4000):
    # Resample whole matches and keep their original game counts (game-weighted estimand).
    diff = point_loss(frame.live, frame.held) - point_loss(frame[baseline], frame.held)
    blocks = (
        pd.DataFrame({"match": frame.match_id, "diff": diff})
        .groupby("match")["diff"]
        .agg(["sum", "size"])
    )
    sums, sizes = blocks["sum"].to_numpy(), blocks["size"].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = []
    for start in range(0, reps, 100):
        idx = rng.integers(len(blocks), size=(min(100, reps - start), len(blocks)))
        draws.extend(sums[idx].sum(axis=1) / sizes[idx].sum(axis=1))
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {
        "comparison": "live minus " + baseline,
        "loss_difference": diff.mean(),
        "low_95": lower,
        "high_95": upper,
    }


def write_results(games, audit, sources, out):
    f = season_features(games)
    forecasts = pd.concat(
        [predict_fold(f, y) for y in range(FIRST_VALIDATION, LAST_YEAR + 1)],
        ignore_index=True,
    )
    labelled = forecasts.dropna(subset=["held"])
    test = labelled[labelled.year >= FIRST_TEST]
    slices = {
        "development_2019_2021": labelled[labelled.year < FIRST_TEST],
        "test_2022_2024": test,
        **{str(y): g for y, g in test.groupby("year")},
        **dict(tuple(test.groupby("tour"))),
        **dict(tuple(test.groupby("slam"))),
    }
    scores = pd.DataFrame(
        [{"sample": label, **row} for label, g in slices.items() for row in metrics(g)]
    )
    scores.to_csv(out / "scores.csv", index=False)
    intervals = pd.DataFrame(
        [
            {"sample": label, **paired_interval(slices[label], name)}
            for label in ["test_2022_2024", str(LAST_YEAR)]
            for name in ["prior_hold", "historical"]
        ]
    )
    intervals.to_csv(out / "paired_intervals.csv", index=False)
    # Bound the effect of informative missing outcomes on the paired comparison.
    # Each unresolved opener can contribute either its hold loss or its break loss.
    missing = forecasts[forecasts.year.ge(FIRST_TEST) & forecasts.held.isna()]
    known_delta = (
        point_loss(test.live, test.held) - point_loss(test.historical, test.held)
    ).sum()
    options = np.array(
        [
            point_loss(missing.live, label) - point_loss(missing.historical, label)
            for label in [0, 1]
        ]
    )
    total_forecasts = len(test) + len(missing)
    pd.DataFrame(
        [
            {
                "sample": "test_2022_2024",
                "unresolved": len(missing),
                "forecastable": total_forecasts,
                "best_possible_delta": (known_delta + options.min(axis=0).sum())
                / total_forecasts,
                "worst_possible_delta": (known_delta + options.max(axis=0).sum())
                / total_forecasts,
            }
        ]
    ).to_csv(out / "missing_label_bounds.csv", index=False)
    bins = np.linspace(0, 1, 11)
    reliability = []
    for sample in ["test_2022_2024", str(LAST_YEAR)]:
        g = slices[sample]
        for model in MODELS:
            for band, bucket in g.groupby(
                pd.cut(g[model], bins, include_lowest=True), observed=True
            ):
                reliability.append(
                    {
                        "sample": sample,
                        "model": model,
                        "band": str(band),
                        "games": len(bucket),
                        "mean_forecast": bucket[model].mean(),
                        "observed_holds": bucket.held.mean(),
                    }
                )
    pd.DataFrame(reliability).to_csv(out / "calibration.csv", index=False)
    forecasts.to_csv(
        out / "forecasts.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    audit.to_csv(out / "coverage.csv", index=False)
    pd.DataFrame(sources).to_csv(out / "inputs_sha256.csv", index=False)
    summary = {
        "source_point_rows": int(audit.source_rows.sum()),
        "source_matches": int(audit.source_matches.sum()),
        "forecastable_games": len(games),
        "valid_games": int(games.held.count()),
        "valid_matches": games.loc[games.held.notna(), "match_id"].nunique(),
        "test_games": len(test),
        "test_forecasts": int((forecasts.year >= FIRST_TEST).sum()),
        "test_matches": test.match_id.nunique(),
        "test_events": sorted(test.slam.unique()),
        "source_editions": len(audit),
        "first_year": int(games.year.min()),
        "last_year": int(games.year.max()),
        "price_replay": "Not run by the forecast script. Requires game clocks and executable quotes.",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "script_sha256": file_hash(Path(__file__)),
        "fit_folds": [
            {
                "score_year": y,
                "last_fit_year": y - 1,
                "training_games": int(((f.year < y) & f.held.notna()).sum()),
            }
            for y in range(FIRST_VALIDATION, LAST_YEAR + 1)
        ],
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    return scores, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    games, audit, sources = read_games(args.data_dir)
    args.out.mkdir(exist_ok=True, parents=True)
    scores, intervals = write_results(games, audit, sources, args.out)
    print(scores[scores["sample"].eq("test_2022_2024")].to_string(index=False))
    print(intervals.to_string(index=False))


if __name__ == "__main__":
    main()
