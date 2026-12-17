"""Cross-match momentum versus opening consensus and historical single-book odds."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "carryover"
DEFAULT_OUT = ROOT / "results" / "carryover"
PIN = "5d1fdba530d236fee3c63f03f10d64741dbdb955"
BLOBS = {
    "atp_matches_2025.csv": "141dc79265fcebcea1f8e000e15aa0acea095752",
    "atp_matches_2026.csv": "6e24e8a95a91aa1623bbde6b3bfb32329fa67823",
    "wta_matches_2025.csv": "97762ec6ce23b92fc9fafa002b1280c54e990975",
    "wta_matches_2026.csv": "6dfe219b152eda3fb98f5d6bb79d51c180075b60",
}
BASE = [
    "market_logit",
    "elo_diff",
    "surface_elo_diff",
    "rest_diff",
    "same_surface_diff",
]
MOM = BASE + ["surprise_diff"]
FEATURES = [
    "source",
    "match_id",
    "date",
    "tour",
    "surface",
    "player_a",
    "player_b",
    "p_market",
    "p_close",
    "odds_a",
    "odds_b",
    "y",
    "history_ok",
    "prev_date_a",
    "prev_date_b",
    "surprise_a",
    "surprise_b",
    *MOM,
]
CLIP = 1e-8
SEED = 7213
MAX_REST_DAYS = 60


def sha256(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def odds_prob(oa, ob):
    if not (np.isfinite(oa) and np.isfinite(ob) and min(oa, ob) > 1):
        return np.nan
    return ob / (oa + ob)


def canonical(name):
    return " ".join(unicodedata.normalize("NFC", str(name)).casefold().split())


def game_margin(score, complete):
    """Signed games won share difference. Exclude nonstandard set formats from this feature."""
    if not complete or not isinstance(score, str):
        return np.nan
    score = re.sub(r"\(\d+\)", "", score)
    parsed = [re.fullmatch(r"(\d+)-(\d+)", token) for token in score.strip().split()]
    if not parsed or any(x is None for x in parsed):
        return np.nan
    pairs = [tuple(map(int, x.groups())) for x in parsed]
    for a, b in pairs:
        if not (
            max(a, b) == 6 and min(a, b) <= 4 or max(a, b) == 7 and min(a, b) in (5, 6)
        ):
            return np.nan
    return sum(a - b for a, b in pairs) / sum(a + b for a, b in pairs)


def load_hf(data):
    tables = []
    for name, expected in BLOBS.items():
        path = data / "hf" / name
        payload = path.read_bytes()
        if (
            hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
            != expected
        ):
            raise ValueError(f"HF file differs from pinned release {PIN}: {path.name}")
        z = pd.read_csv(path)
        # The provider publishes fair consensus probabilities and cross-book best closing prices.
        # Only the unsigned opening/closing probabilities are used. Portfolio prices stay missing.
        table = pd.DataFrame(
            {
                "match_id": z.match_id,
                "date": pd.to_datetime(z.start_time_utc, utc=True)
                .dt.tz_localize(None)
                .dt.normalize(),
                "tour": name[:3].upper(),
                "surface": z.surface,
                "w": z.winner_id,
                "l": z.loser_id,
                "p_w": z.winner_open_prob,
                "pc_w": z.winner_close_prob,
                "odds_w": np.nan,
                "odds_l": np.nan,
                "score": z.score,
                "complete": z.score.fillna("").str.fullmatch(r"[0-9()\- ]+"),
                "best_of": z.best_of,
            }
        )
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def transcribe_legacy(workbooks, data):
    """Rebuild compact workbook-derived inputs; openpyxl is required only for this option."""
    frames, manifest = [], []
    for label, sub in [("ATP", "atp_mens_tour"), ("WTA", "wta_womens_tour")]:
        for season in range(2013, 2024):
            path = workbooks / sub / f"{season}.xlsx"
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Unknown extension is not supported"
                )
                z = pd.read_excel(path)
            date = pd.to_datetime(z.Date, errors="coerce")
            # Some source rows in 2013 have a year offset of months. Omit earlier
            # calendar years except December (cross-year season boundary).
            bad = (
                date.isna()
                | (date < pd.Timestamp(season - 1, 12, 1))
                | (date > pd.Timestamp(season, 12, 31))
            )
            manifest.append(
                {
                    "filename": f"{sub}/{path.name}",
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "rows": len(z),
                    "invalid_season_dates": int(bad.sum()),
                }
            )
            for i, r in z.loc[~bad].iterrows():
                pairs = []
                for n in range(1, 6):
                    w, l = r.get(f"W{n}"), r.get(f"L{n}")
                    if pd.notna(w) and pd.notna(l):
                        pairs.append(f"{int(w)}-{int(l)}")
                frames.append(
                    (
                        f"{label}_{season}_{i + 2}",
                        date.loc[i].date(),
                        label,
                        r.Surface,
                        canonical(r.Winner),
                        canonical(r.Loser),
                        r.B365W,
                        r.B365L,
                        " ".join(pairs),
                        r.Comment == "Completed",
                        r["Best of"],
                    )
                )
    frame = pd.DataFrame(
        frames,
        columns=[
            "match_id",
            "date",
            "tour",
            "surface",
            "w",
            "l",
            "odds_w",
            "odds_l",
            "score",
            "complete",
            "best_of",
        ],
    )
    frame.to_csv(
        data / "legacy_b365.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(manifest).to_csv(data / "workbooks_sha256.csv", index=False)


def load_legacy(data):
    z = pd.read_csv(data / "legacy_b365.csv.gz", parse_dates=["date"])
    for c in ["odds_w", "odds_l"]:
        z[c] = pd.to_numeric(z[c], errors="coerce")
    z["p_w"] = [odds_prob(a, b) for a, b in zip(z.odds_w, z.odds_l)]
    z["pc_w"] = np.nan
    return z


def validate_matches(g):
    g = g.copy()
    g["surface"] = g.surface.fillna("Unknown")
    g["best_of"] = g.best_of.fillna(0)
    for c in ["w", "l", "date", "match_id", "tour", "surface"]:
        if g[c].isna().any():
            raise ValueError(f"Missing {c}")
    if g.match_id.duplicated().any():
        raise ValueError("Duplicate match ID")
    if (g.w == g.l).any():
        raise ValueError("Identical player identifiers")
    for col in ["p_w", "pc_w"]:
        g.loc[~g[col].between(0, 1, inclusive="neither"), col] = np.nan
    g["margin"] = [
        game_margin(score, complete) for score, complete in zip(g.score, g.complete)
    ]
    return g.sort_values(["date", "match_id"], kind="stable")


def elo_win(ra, rb):
    return 1 / (1 + 10 ** ((rb - ra) / 400))


def make_features(source, matches):
    """Issue all date-D forecasts from earlier dates; update state only after emitting that day."""
    elo = defaultdict(lambda: 1500.0)
    surface_elo = defaultdict(lambda: 1500.0)
    previous = {}
    moment = defaultdict(
        lambda: [10.0, 40.0]
    )  # slope prior 0.25, 40 pseudo-units of x squared
    rows = []
    g = validate_matches(matches)
    for day, day_rows in g.groupby("date", sort=True):
        elo_updates = Counter()
        surf_updates = Counter()
        candidates = defaultdict(list)
        slope_updates = defaultdict(lambda: [0.0, 0.0])
        for m in day_rows.itertuples(index=False):
            # Stable source IDs for Hugging Face; exact tour-scoped names for workbooks.
            a, b = sorted((m.w, m.l))
            ka, kb = (m.tour, a), (m.tour, b)
            sa, sb = (*ka, m.surface), (*kb, m.surface)
            pa, pb = previous.get(ka), previous.get(kb)
            gap_a = (day - pa[0]).days if pa else 999
            gap_b = (day - pb[0]).days if pb else 999
            valid = bool(
                pa
                and pb
                and max(gap_a, gap_b) <= MAX_REST_DAYS
                and np.isfinite(pa[1])
                and np.isfinite(pb[1])
            )
            p = m.p_w if a == m.w else 1 - m.p_w
            close = m.pc_w if a == m.w else 1 - m.pc_w
            odds_a, odds_b = (m.odds_w, m.odds_l) if a == m.w else (m.odds_l, m.odds_w)
            y = float(a == m.w) if m.complete else np.nan
            residual_a, residual_b = (
                (pa[1] if pa else np.nan),
                (pb[1] if pb else np.nan),
            )
            logit = np.log(p / (1 - p)) if np.isfinite(p) else np.nan
            rows.append(
                (
                    source,
                    m.match_id,
                    day,
                    m.tour,
                    m.surface,
                    a,
                    b,
                    p,
                    close,
                    odds_a,
                    odds_b,
                    y,
                    valid,
                    pa[0] if pa else pd.NaT,
                    pb[0] if pb else pd.NaT,
                    residual_a,
                    residual_b,
                    logit,
                    (elo[ka] - elo[kb]) / 400,
                    (surface_elo[sa] - surface_elo[sb]) / 400,
                    np.log1p(min(gap_a, MAX_REST_DAYS))
                    - np.log1p(min(gap_b, MAX_REST_DAYS)),
                    int(bool(pa and pa[2] == m.surface))
                    - int(bool(pb and pb[2] == m.surface)),
                    residual_a - residual_b,
                )
            )
            # Current outcome, scoreline and all post-match observations first enter here.
            if m.complete:
                delta = 24 * (y - elo_win(elo[ka], elo[kb]))
                ds = 24 * (y - elo_win(surface_elo[sa], surface_elo[sb]))
                elo_updates[ka] += delta
                elo_updates[kb] -= delta
                surf_updates[sa] += ds
                surf_updates[sb] -= ds
            level = (m.tour, m.surface, m.best_of)
            xy, xx = moment[level]
            residual = np.nan
            if np.isfinite(m.p_w) and np.isfinite(m.margin):
                x = 2 * m.p_w - 1
                residual = m.margin - (xy / xx) * x
                slope_updates[level][0] += x * m.margin
                slope_updates[level][1] += x * x
            candidates[(m.tour, m.w)].append((day, residual, m.surface))
            candidates[(m.tour, m.l)].append((day, -residual, m.surface))
        for k, v in candidates.items():
            # Date-only legacy schedule: never infer order from winner, draw, or row number.
            previous[k] = v[0] if len(v) == 1 else (day, np.nan, None)
        for k, delta in elo_updates.items():
            elo[k] += delta
        for k, delta in surf_updates.items():
            surface_elo[k] += delta
        for k, (xy, xx) in slope_updates.items():
            moment[k][0] += xy
            moment[k][1] += xx
    return pd.DataFrame(rows, columns=FEATURES)


def estimate(train, test, fields):
    # No intercept or mean centring. Swapping the named players exactly complements the odds.
    x = train[fields].to_numpy()
    scale = np.sqrt((x * x).mean(axis=0))
    scale[scale < 1e-8] = 1.0
    fit = LogisticRegression(fit_intercept=False, C=1, max_iter=300)
    fit.fit(x / scale, train.y)
    return fit.predict_proba(test[fields].to_numpy() / scale)[:, 1], fit.coef_[
        0
    ] / scale


def walk_forward(features, first_test):
    folds = []
    for year in sorted(features.date.dt.year.unique()):
        if year < first_test:
            continue
        train = features[
            (features.date.dt.year < year)
            & features.history_ok
            & features.y.notna()
            & features.p_market.notna()
        ]
        test = features[
            (features.date.dt.year == year)
            & features.history_ok
            & features.p_market.notna()
        ].copy()
        if test.empty:
            continue
        if len(train) < 100:
            raise ValueError("Insufficient warm-up for annual fit")
        test["p_base"], _ = estimate(train, test, BASE)
        test["p_momentum"], coefficients = estimate(train, test, MOM)
        test["surprise_logodds_per_point10"] = 0.10 * coefficients[-1]
        test["n_train"] = len(train)
        test["last_train_date"] = train.date.max()
        folds.append(test)
    return pd.concat(folds, ignore_index=True)


def loss(y, p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return -np.where(y == 1, np.log(p), np.log1p(-p))


def forecast_scores(forecasts):
    out = []
    for source, g in forecasts.dropna(subset=["y"]).groupby("source"):
        sections = [("all", g)] + [(str(y), s) for y, s in g.groupby(g.date.dt.year)]
        sections += list(g.groupby("tour"))
        sections.append(("large_prior_surprise_gap", g[g.surprise_diff.abs().ge(0.25)]))
        gap_a = (g.date - g.prev_date_a).dt.days
        gap_b = (g.date - g.prev_date_b).dt.days
        for minimum in [2, 7]:
            sections.append(
                (
                    f"both_priors_at_least_{minimum}_days_old",
                    g[gap_a.ge(minimum) & gap_b.ge(minimum)],
                )
            )
        for scope, z in sections:
            for name in ["p_market", "p_base", "p_momentum", "p_close"]:
                sample = z.dropna(subset=[name])
                if sample.empty:
                    continue
                out.append(
                    {
                        "source": source,
                        "period": scope,
                        "model": name,
                        "n": len(sample),
                        "log_loss": loss(sample.y, sample[name]).mean(),
                        "brier": ((sample[name] - sample.y) ** 2).mean(),
                        "mean_p": sample[name].mean(),
                        "actual": sample.y.mean(),
                    }
                )
    return pd.DataFrame(out)


def paired_uncertainty(forecasts):
    rng = np.random.default_rng(SEED)
    out = []
    for source, g in forecasts.dropna(subset=["y"]).groupby("source"):
        for baseline in ["p_base", "p_market"]:
            diff = loss(g.y, g.p_momentum) - loss(g.y, g[baseline])
            weeks = g.date.dt.to_period("W-SUN")
            blocks = (
                pd.DataFrame({"week": weeks, "delta": diff})
                .groupby("week")
                .delta.agg(["sum", "count"])
            )
            total = blocks["sum"].to_numpy()
            n = blocks["count"].to_numpy()
            draws = []
            for _ in range(20):
                sampled = rng.integers(len(n), size=(100, len(n)))
                draws.extend(total[sampled].sum(axis=1) / n[sampled].sum(axis=1))
            lo, hi = np.quantile(draws, [0.025, 0.975])
            out.append(
                {
                    "source": source,
                    "baseline": baseline,
                    "n": len(g),
                    "weeks": len(blocks),
                    "momentum_minus_baseline": diff.mean(),
                    "low_95": lo,
                    "high_95": hi,
                }
            )
    return pd.DataFrame(out)


def trade_scenario(f):
    """One side per match, only with attributable single-book prices. Form the order before settlement."""
    f = f[f.source.eq("TennisData_B365")].copy()
    ev_a = f.p_momentum * f.odds_a - 1
    ev_b = (1 - f.p_momentum) * f.odds_b - 1
    lift = f.p_momentum - f.p_base
    side = np.select(
        [(ev_a >= 0.02) & (lift >= 0.005), (ev_b >= 0.02) & (lift <= -0.005)],
        ["A", "B"],
        default="",
    )
    f["side"] = side
    f = f[f.side.ne("")].copy()
    f["posted_odds"] = np.where(f.side.eq("A"), f.odds_a, f.odds_b)
    f["net_units"] = np.where(
        f.y.isna(),
        np.nan,
        np.where(f.y.eq(f.side.eq("A").astype(int)), f.posted_odds - 1, -1),
    )
    rows = []
    for name, g in [("all", f), *[(str(y), s) for y, s in f.groupby(f.date.dt.year)]]:
        known = g.net_units.dropna()
        unknown = g[g.net_units.isna()]
        rows.append(
            {
                "period": name,
                "orders": len(g),
                "normal_settlements": len(known),
                "unverified_settlements": len(unknown),
                "known_profit_units": known.sum(),
                "known_roi": known.mean(),
                "net_if_all_unknown_lose": known.sum() - len(unknown),
                "net_if_all_unknown_win": known.sum() + (unknown.posted_odds - 1).sum(),
                "quote_type": "archived Bet365 price, exact quote time/depth unavailable",
            }
        )
    return f, pd.DataFrame(rows)


def run(data=DEFAULT_DATA, out=DEFAULT_OUT):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sets = [
        ("HF_open", load_hf(data), 2026),
        ("TennisData_B365", load_legacy(data), 2020),
    ]
    results, coverage = [], []
    for name, g, first in sets:
        feat = make_features(name, g)
        f = walk_forward(feat, first)
        eval_rows = feat[feat.date.dt.year.ge(first)]
        coverage.append(
            {
                "source": name,
                "source_rows": len(g),
                "start": g.date.min(),
                "end": g.date.max(),
                "test_universe": len(eval_rows),
                "missing_price": int(eval_rows.p_market.isna().sum()),
                "no_usable_history": int((~eval_rows.history_ok).sum()),
                "forecasted": len(f),
                "scored": int(f.y.notna().sum()),
                "unverified_outcomes": int(f.y.isna().sum()),
            }
        )
        results.append(f)
    f = pd.concat(results, ignore_index=True)
    scores = forecast_scores(f)
    intervals = paired_uncertainty(f)
    trades, perf = trade_scenario(f)
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(out / "coverage.csv", index=False)
    scores.to_csv(out / "scores.csv", index=False)
    intervals.to_csv(out / "uncertainty.csv", index=False)
    trades.to_csv(
        out / "recorded_price_orders.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    perf.to_csv(out / "recorded_price_scenario.csv", index=False)
    f.to_csv(
        out / "forecasts.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    # Both models scored on exactly the same matches in each calibration bin.
    labelled = f.dropna(subset=["y"]).copy()
    labelled["probability_band"] = pd.cut(
        labelled.p_momentum, np.linspace(0, 1, 11), include_lowest=True
    ).astype(str)
    labelled.groupby(["source", "probability_band"]).agg(
        n=("y", "size"), mean_p=("p_momentum", "mean"), actual=("y", "mean")
    ).reset_index().to_csv(out / "calibration.csv", index=False)
    annual_effect = (
        f.assign(fit_year=f.date.dt.year)
        .groupby(["source", "fit_year"])
        .agg(
            n_train=("n_train", "first"),
            last_train_date=("last_train_date", "first"),
            log_odds_per_0_10_prior_surprise_difference=(
                "surprise_logodds_per_point10",
                "first",
            ),
        )
        .reset_index()
    )
    annual_effect["prob_change_from_0_50"] = (
        1 / (1 + np.exp(-annual_effect.log_odds_per_0_10_prior_surprise_difference))
        - 0.5
    )
    annual_effect.to_csv(out / "annual_effects.csv", index=False)
    inputs = [*sorted((data / "hf").glob("*.csv")), data / "legacy_b365.csv.gz"]
    j = {
        "hf_commit": PIN,
        "hf_attribution": "Min Maxxxer / Tennis Odds Actor (CC BY 4.0)",
        "hf_dataset": "https://huggingface.co/datasets/minmaxxxer/atp-wta-matches-with-odds",
        "legacy_source": "https://www.tennis-data.co.uk/data.php",
        "hf_opening_execution_verified": False,
        "legacy_quote_time_verified": False,
        "inputs": {str(p.relative_to(data)): sha256(p) for p in inputs},
    }
    (out / "manifest.json").write_text(json.dumps(j, indent=2) + "\n")
    for label, table in [
        ("1. Coverage", coverage),
        ("2. Held-out probability scores", scores[scores.period.eq("all")]),
        ("3. Paired log loss difference and 95% week-block intervals", intervals),
        ("4. Historical Bet365 recorded-price scenario, one-unit stakes", perf),
    ]:
        print("\n" + label)
        print(table.round(5).to_string(index=False))
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--rebuild-workbooks",
        type=Path,
        help="Optional Tennis_DataKag directory with ATP/WTA annual xlsx files",
    )
    a = p.parse_args()
    if a.rebuild_workbooks:
        transcribe_legacy(a.rebuild_workbooks, a.data_dir)
    run(a.data_dir, a.out)


if __name__ == "__main__":
    main()
