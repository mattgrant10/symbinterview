"""Estimate post-break hold and match-win probabilities using forward-only Grand Slam data."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from itertools import groupby
from math import comb
from pathlib import Path

import hold_backtest as original
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = [
    "mechanical_logit",
    "h_breaker",
    "h_broken",
    "set_margin",
    "game_margin",
    "sets_played",
    "end_set",
    "changeover",
    "women",
]
PATH = ["love", "deuce", "love_changeover", "deuce_changeover"]
SCORE_YEARS = range(2019, 2025)
EVAL_YEAR = 2022
BOOT = 3000


def tie_rule(slam, year, deciding):
    """At tied games return the tiebreak trigger and number of points required."""
    if not deciding:
        return 6, 7
    if year >= 2022 or (slam == "ausopen" and year >= 2019):
        return 6, 10
    if slam == "usopen":
        return 6, 7
    if slam == "wimbledon" and year >= 2019:
        return 12, 7
    return 0, 0  # advantage set


def tie_winner(rows, start, target):
    points = [r for r in rows if not original.annotation(r)]
    wins = [0, 0]
    if not points:
        return None
    first_server = points[0]["PointServer"]
    if first_server not in ["1", "2"]:
        return None
    for i, r in enumerate(points):
        expected_server = (
            int(first_server) if ((i + 1) // 2) % 2 == 0 else 3 - int(first_server)
        )
        if (
            r["PointNumber"] != str(start + 1 + i)
            or r["PointWinner"] not in ("1", "2")
            or r["PointServer"] != str(expected_server)
        ):
            return None
        winner = int(r["PointWinner"])
        wins[winner - 1] += 1
        terminal = max(wins) >= target and abs(wins[0] - wins[1]) >= 2
        if terminal != (i == len(points) - 1):
            return None
        if r["GameWinner"] not in ("", "0") and (
            not terminal or r["GameWinner"] != str(winner)
        ):
            return None
    return winner


def scan_match(match_rows, meta, year, slam, counts):
    """Emit a decision at the completed break, retaining it if later observations fail."""
    mid = meta["match_id"]
    tour = {"1": "men", "2": "women", "M": "men", "W": "women"}.get(
        meta["match_num"][:1]
    )
    if tour is None:
        counts["unknown_tour"] += 1
        return []
    names = [
        original.player_key(meta[k], mid, i)
        for i, k in enumerate(("player1", "player2"), 1)
    ]
    if names[0] == names[1]:
        counts["ambiguous_players"] += 1
        return []
    target = 3 if tour == "men" else 2
    sets = [0, 0]
    games = [0, 0]
    previous_point = total_games = 0
    expected_server = None
    events = []
    pending = None
    final_winner = None
    cumulative = slam in ("ausopen", "frenchopen") and year >= 2018
    for (set_text, game_text), chunk in groupby(
        match_rows, lambda r: (r["SetNo"], r["GameNo"])
    ):
        rows = list(chunk)
        if not any(not original.annotation(r) for r in rows):
            continue
        sn = sum(sets) + 1
        gn = sum(games) + 1
        expected_raw = total_games + 1 if cumulative else gn
        if set_text != str(sn) or game_text != str(expected_raw):
            counts["suffix_bad_key"] += 1
            break
        tb_at, t_points = tie_rule(slam, year, min(sets) == target - 1)
        tb = tb_at > 0 and games == [tb_at, tb_at]
        p_rows = [r for r in rows if not original.annotation(r)]
        if expected_server is not None and p_rows[0]["PointServer"] != str(
            expected_server
        ):
            counts["suffix_serve_order"] += 1
            break
        if tb:
            winner = tie_winner(rows, previous_point, t_points)
            if winner is None:
                counts["suffix_bad_tiebreak"] += 1
                break
            server = int(p_rows[0]["PointServer"])
            held = True  # tiebreaks never produce signals
        else:
            decoded, reason = original.decode_game(rows, previous_point)
            if decoded is None:
                counts["suffix_" + reason] += 1
                break
            server, held, server_points, _ = decoded
            winner = server if held else 3 - server
            if pending is not None:
                if server != pending["breaker_side"]:
                    raise ValueError(f"Inconsistent pending service order in {mid}")
                pending["y_hold"] = int(held)
                pending = None
        previous_point = int(p_rows[-1]["PointNumber"])
        games[winner - 1] += 1
        total_games += 1
        ended_set = tb or (max(games) >= 6 and abs(games[0] - games[1]) >= 2)
        if any(
            r["SetWinner"] not in ("", "0")
            and (i != len(p_rows) - 1 or not ended_set or r["SetWinner"] != str(winner))
            for i, r in enumerate(p_rows)
        ):
            counts["suffix_conflicting_set"] += 1
            if (
                events
                and events[-1].get("next_set_no") == sn
                and events[-1].get("next_game_no") == gn
            ):
                events[-1]["y_hold"] = np.nan
            break
        if ended_set:
            sets[winner - 1] += 1
            games = [0, 0]
        if sets[winner - 1] == target:
            final_winner = winner
            counts["normally_completed"] += 1
            break
        expected_server = 3 - server
        if held:
            continue
        br = winner - 1
        op = 1 - br
        next_tb_at, _ = tie_rule(slam, year, min(sets) == target - 1)
        next_tb = next_tb_at > 0 and games == [next_tb_at, next_tb_at]
        event = {
            "year": year,
            "slam": slam,
            "surface": original.SURFACES[slam],
            "tour": tour,
            "match_id": mid,
            "set_no": sn,
            "game_no": gn,
            "breaker": names[br],
            "broken": names[op],
            "breaker_side": winner,
            "terminal_point_number": previous_point,
            "elapsed_end": p_rows[-1]["ElapsedTime"],
            "break_type": "love"
            if server_points == 0
            else "deuce"
            if server_points >= 3
            else "middle",
            "sets_b": sets[br],
            "sets_o": sets[op],
            "games_b": games[br],
            "games_o": games[op],
            "end_set": int(ended_set),
            "changeover": int(not ended_set and gn > 1 and gn % 2 == 1),
            "regular_next": int(not next_tb),
            "next_set_no": sum(sets) + 1,
            "next_game_no": sum(games) + 1,
            "y_hold": np.nan,
            "y_match": np.nan,
        }
        events.append(event)
        if not next_tb:
            pending = event
        else:
            counts["leads_to_tiebreak"] += 1
    if final_winner:
        if meta.get("winner", "") not in ("", str(final_winner)):
            counts["match_metadata_disagreement"] += 1
        else:
            for e in events:
                e["y_match"] = int(e["breaker_side"] == final_winner)
    return events


def extract(data_dir):
    events, coverage = [], []
    for file in sorted(data_dir.glob("????-*-points.csv")):
        y, slam, _ = file.name.split("-")
        year = int(y)
        if slam not in original.SURFACES or not 2011 <= year <= 2024:
            continue
        with file.with_name(file.name.replace("points", "matches")).open(
            encoding="utf-8-sig", newline=""
        ) as f:
            meta = {r["match_id"]: r for r in csv.DictReader(f)}
        counts = Counter()
        seen = set()
        with file.open(encoding="utf-8-sig", newline="") as f:
            for mid, rows in groupby(csv.DictReader(f), lambda r: r["match_id"]):
                if mid in seen or mid not in meta:
                    counts["repeat_or_unknown_match_fragment"] += 1
                    continue
                seen.add(mid)
                counts["source_matches"] += 1
                found = scan_match(rows, meta[mid], year, slam, counts)
                events.extend(found)
                counts["same_match_decisions"] += len(found)
        coverage.append({"year": year, "slam": slam, **counts})
    return pd.DataFrame(events), pd.DataFrame(coverage).fillna(0)


def hold_strengths(games, events):
    """Score both sides at break completion with a prior-season-only fitted hold model."""
    games = games.copy()
    games["game_no"] *= 3
    games["event_id"] = -1
    pieces = [games]
    for side, (server, receiver) in enumerate(
        [("breaker", "broken"), ("broken", "breaker")], 1
    ):
        virtual = events.rename(columns={server: "server", receiver: "receiver"}).copy()
        virtual["game_no"] = 3 * virtual.game_no + side
        virtual["held"] = np.nan
        virtual["serve_points_won"] = 0
        virtual["points"] = 0
        virtual["event_id"] = virtual.index
        pieces.append(virtual[games.columns])
    seq = pd.concat(pieces, ignore_index=True)
    features = original.season_features(seq)
    features = features.merge(
        seq[original.KEY + ["event_id"]], on=original.KEY, validate="one_to_one"
    )
    output = events.copy()
    output["h_breaker"] = np.nan
    output["h_broken"] = np.nan
    for year in range(2013, 2025):
        train = features[(features.year < year) & features.held.notna()]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=300))
        model.fit(train[original.LIVE], train.held)
        virtual = features[(features.year == year) & (features.event_id >= 0)]
        for i, col in [(1, "h_breaker"), (2, "h_broken")]:
            side = virtual[virtual.game_no.mod(3) == i]
            output.loc[side.event_id, col] = model.predict_proba(side[original.LIVE])[
                :, 1
            ]
    return output.dropna(subset=["h_breaker", "h_broken"]).reset_index(drop=True)


def advantage_game(p):
    q = 1 - p
    return p**4 * (1 + 4 * q + 10 * q * q) + 20 * p**3 * q**3 * p**2 / (p**2 + q**2)


POINT_GRID = np.linspace(0.0001, 0.9999, 12001)
HOLD_GRID = advantage_game(POINT_GRID)


def tail_and_tie(a, b, n_a, n_b, tie_wins):
    """Probability of more than, or exactly, tie_wins successes in two binomials."""
    above = np.zeros_like(a)
    equal = np.zeros_like(a)
    for i in range(n_a + 1):
        x = comb(n_a, i) * a**i * (1 - a) ** (n_a - i)
        for j in range(max(0, tie_wins - i), n_b + 1):
            y = comb(n_b, j) * b**j * (1 - b) ** (n_b - j)
            if i + j == tie_wins:
                equal += x * y
            else:
                above += x * y
    return above, equal


def set_equity(h, h_opp, g, o, tb_at, tb_length):
    """Constant-strength set equity. Player of interest serves the next game."""
    r = 1 - h_opp
    win_pair = h * r
    lose_pair = (1 - h) * (1 - r)
    split = 1 - win_pair - lose_pair
    adv = win_pair / (win_pair + lose_pair)
    tb = adv
    if tb_at:
        p = np.interp(h, HOLD_GRID, POINT_GRID)
        q = 1 - np.interp(h_opp, HOLD_GRID, POINT_GRID)
        above, tie = tail_and_tie(p, q, tb_length - 1, tb_length - 1, tb_length - 1)
        tb = above + tie * p * q / (p * q + (1 - p) * (1 - q))

    def tied(n):
        if not tb_at:
            return adv
        cycles = tb_at - n
        if cycles < 0:
            raise ValueError("Scoring state beyond a scheduled tiebreak")
        return adv * (1 - split**cycles) + split**cycles * tb

    if min(g, o) >= 5:
        if g == o:
            return tied(g)
        if g == o + 1:
            return h + (1 - h) * tied(g)
        if o == g + 1:
            return h * tied(o)
        raise ValueError("Non-live score")
    remaining = 10 - g - o
    ahead, tie = tail_and_tie(h, r, (remaining + 1) // 2, remaining // 2, 5 - g)
    return ahead + tie * tied(5)


def future_set_equities(sets_needed, regular, deciding):
    """Value each possible set score before the first game of the next set."""
    equities = {}
    for won in range(sets_needed):
        equities[sets_needed, won] = np.ones_like(regular)
        equities[won, sets_needed] = np.zeros_like(regular)
    for won in reversed(range(sets_needed)):
        for lost in reversed(range(sets_needed)):
            p_set = deciding if won == lost == sets_needed - 1 else regular
            equities[won, lost] = (
                p_set * equities[won + 1, lost] + (1 - p_set) * equities[won, lost + 1]
            )
    return equities


def mechanical(frame):
    output = pd.Series(index=frame.index, dtype=float)
    # Rules and scores are known when the signal occurs.
    rules = frame.apply(lambda r: tie_rule(r.slam, r.year, True), axis=1)
    g = frame.assign(tb_at=[x[0] for x in rules], tb_len=[x[1] for x in rules])
    for (tour, t_at, t_len), group in g.groupby(["tour", "tb_at", "tb_len"]):
        need = 3 if tour == "men" else 2
        h = group.h_breaker.to_numpy()
        other = group.h_broken.to_numpy()
        regular = set_equity(h, other, 0, 0, 6, 7)
        deciding = set_equity(h, other, 0, 0, t_at, t_len)

        future = future_set_equities(need, regular, deciding)

        for (a, b, ga, gb), positions in group.groupby(
            ["sets_b", "sets_o", "games_b", "games_o"]
        ).indices.items():
            i = np.asarray(positions)
            at, length = (t_at, t_len) if min(a, b) == need - 1 else (6, 7)
            cur = set_equity(h[i], other[i], ga, gb, at, length)
            output.loc[group.index[i]] = (
                cur * future[a + 1, b][i] + (1 - cur) * future[a, b + 1][i]
            )
    return output


def add_design(frame):
    f = frame.copy()
    f["mechanical"] = mechanical(f)
    f["mechanical_logit"] = logit(f.mechanical.clip(1e-8, 1 - 1e-8))
    f["game_margin"] = f.games_b - f.games_o
    f["set_margin"] = f.sets_b - f.sets_o
    f["sets_played"] = f.sets_b + f.sets_o
    f["women"] = f.tour.eq("women").astype(int)
    for kind in ("love", "deuce"):
        f[kind] = f.break_type.eq(kind).astype(int)
        f[kind + "_changeover"] = f[kind] * f.changeover
    return f


def annual_fit(frame, years=SCORE_YEARS):
    forecasts = []
    for y in years:
        test = frame[frame.year == y].copy()
        test["sample"] = "evaluation" if y >= EVAL_YEAR else "development"
        for outcome in ["match", "hold"]:
            train = frame[(frame.year < y) & frame["y_" + outcome].notna()]
            eligible = (
                test.regular_next.eq(1)
                if outcome == "hold"
                else pd.Series(True, index=test.index)
            )
            test["train_n_" + outcome] = len(train)
            for kind, cols in [("base", BASE), ("path", BASE + PATH)]:
                model = make_pipeline(
                    StandardScaler(), LogisticRegression(C=1, max_iter=400)
                )
                model.fit(train[cols], train["y_" + outcome])
                test.loc[eligible, "p_" + outcome + "_" + kind] = model.predict_proba(
                    test.loc[eligible, cols]
                )[:, 1]
        forecasts.append(test)
    return pd.concat(forecasts, ignore_index=True)


def paired_statistics(frame, outcome):
    label = "y_" + outcome
    group = frame.dropna(subset=[label]).copy()
    y = group[label]
    b = group["p_" + outcome + "_base"]
    p = group["p_" + outcome + "_path"]
    delta = original.point_loss(p, y) - original.point_loss(b, y)
    resid = y - b
    sums = (
        pd.DataFrame(
            {
                "match": group.match_id,
                "n": 1,
                "delta": delta,
                "n_love": group.love,
                "n_deuce": group.deuce,
                "r_love": resid * group.love,
                "r_deuce": resid * group.deuce,
            }
        )
        .groupby("match")
        .sum()
        .to_numpy()
    )

    def ratio(a):
        n, loss, nl, nd, rl, rd = a.T
        return np.column_stack((loss / n, rl / nl - rd / nd))

    est = ratio(sums.sum(axis=0, keepdims=True))[0]
    rng = np.random.default_rng(173)
    draws = []
    for batch in range(0, BOOT, 100):
        ids = rng.integers(len(sums), size=(min(100, BOOT - batch), len(sums)))
        draws.append(ratio(sums[ids].sum(axis=1)))
    lo, hi = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0)
    return [
        {
            "outcome": outcome,
            "measure": name,
            "estimate": e,
            "low95": l,
            "high95": u,
            "events": len(group),
            "matches": group.match_id.nunique(),
            "love_n": int(group.love.sum()),
            "deuce_n": int(group.deuce.sum()),
        }
        for name, e, l, u in zip(
            ["logloss_path_minus_base", "residual_love_minus_deuce"], est, lo, hi
        )
    ]


def report(forecasts, out):
    evals = forecasts[forecasts.year >= EVAL_YEAR]
    rows = []
    band_rows = []
    strata = []
    interval = []
    missing = []
    periods = {
        "evaluation": evals,
        "development": forecasts[forecasts.year < EVAL_YEAR],
        **{str(y): f for y, f in evals.groupby("year")},
    }
    for period, subset in periods.items():
        for outcome in ["match", "hold"]:
            label = "y_" + outcome
            elig = subset[subset["p_" + outcome + "_base"].notna()]
            scored = elig.dropna(subset=[label])
            for m in ["base", "path"]:
                pred = "p_" + outcome + "_" + m
                p = scored[pred]
                y = scored[label]
                rows.append(
                    {
                        "sample": period,
                        "outcome": outcome,
                        "model": m,
                        "forecasts": len(elig),
                        "scored": len(y),
                        "matches": scored.match_id.nunique(),
                        "event_rate": y.mean(),
                        "mean_prediction": p.mean(),
                        "log_loss": original.point_loss(p, y).mean(),
                        "brier": ((p - y) ** 2).mean(),
                    }
                )
                if period == "evaluation":
                    for band, g in scored.groupby(
                        pd.cut(p, np.linspace(0, 1, 11), include_lowest=True),
                        observed=True,
                    ):
                        band_rows.append(
                            {
                                "outcome": outcome,
                                "model": m,
                                "band": str(band),
                                "events": len(g),
                                "predicted": g[pred].mean(),
                                "observed": g[label].mean(),
                            }
                        )
            if period in ("evaluation", "2024"):
                interval.extend(
                    dict(sample=period, **row)
                    for row in paired_statistics(elig, outcome)
                )
            if period != "evaluation":
                continue
            for dims in (
                ["break_type"],
                ["break_type", "tour"],
                ["break_type", "end_set", "changeover"],
            ):
                for keys, g in elig.groupby(dims):
                    if not isinstance(keys, tuple):
                        keys = (keys,)
                    z = g.dropna(subset=[label])
                    strata.append(
                        {
                            **dict(zip(dims, keys)),
                            "stratum": " / ".join(dims),
                            "outcome": outcome,
                            "forecasts": len(g),
                            "scored": len(z),
                            "matches": z.match_id.nunique(),
                            "observed": z[label].mean(),
                            "base": z["p_" + outcome + "_base"].mean(),
                            "path": z["p_" + outcome + "_path"].mean(),
                            "base_residual_pp": 100
                            * (z[label] - z["p_" + outcome + "_base"]).mean(),
                        }
                    )
            unresolved = elig[elig[label].isna()]
            unknown = [
                original.point_loss(unresolved["p_" + outcome + "_path"], v)
                - original.point_loss(unresolved["p_" + outcome + "_base"], v)
                for v in [0, 1]
            ]
            known = (
                original.point_loss(scored["p_" + outcome + "_path"], scored[label])
                - original.point_loss(scored["p_" + outcome + "_base"], scored[label])
            ).sum()
            missing.append(
                {
                    "outcome": outcome,
                    "unlabelled": len(unresolved),
                    "forecasts": len(elig),
                    "best_loss_delta": (known + np.min(unknown, axis=0).sum())
                    / len(elig),
                    "worst_loss_delta": (known + np.max(unknown, axis=0).sum())
                    / len(elig),
                }
            )
    tables = {
        k: pd.DataFrame(v)
        for k, v in [
            ("scores", rows),
            ("intervals", interval),
            ("strata", strata),
            ("calibration", band_rows),
            ("missing_bounds", missing),
        ]
    }
    for k, v in tables.items():
        v.to_csv(out / (k + ".csv"), index=False)
    display = tables["scores"].loc[
        lambda d: d["sample"] == "evaluation",
        [
            "outcome",
            "model",
            "scored",
            "matches",
            "mean_prediction",
            "event_rate",
            "log_loss",
            "brier",
        ],
    ]
    print("\n1. Post-break hold and match forecasts, 2022–2024")
    print(display.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\n2. Love versus deuce and incremental forecast loss")
    print(
        tables["intervals"]
        .query("sample=='evaluation'")
        .to_string(index=False, float_format=lambda x: f"{x:.5f}")
    )
    print("\n3. Outcome frequencies by break path")
    print(
        tables["strata"]
        .query("stratum=='break_type'")[
            [
                "outcome",
                "break_type",
                "scored",
                "observed",
                "base",
                "path",
                "base_residual_pp",
            ]
        ]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print("\n4. Calibration by predicted-probability band")
    print(
        tables["calibration"]
        .query("model=='path'")
        .to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )
    return tables


def run(data_dir, out):
    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    games, base_audit, sources = original.read_games(data_dir)
    events, coverage = extract(data_dir)
    if events.duplicated(original.KEY).any():
        raise ValueError("Duplicate post-break decisions.")
    base_audit.to_csv(out / "original_coverage.csv", index=False)
    pd.DataFrame(sources).to_csv(out / "inputs.csv", index=False)
    coverage.to_csv(out / "coverage.csv", index=False)
    all_events = add_design(hold_strengths(games, events))
    forecast = annual_fit(all_events)
    forecast.to_csv(
        out / "forecasts.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    tables = report(forecast, out)
    summary = {
        "source_matches": int(coverage.source_matches.sum()),
        "source_point_rows": int(base_audit.source_rows.sum()),
        "total_nonterminal_breaks_2011_2024": len(events),
        "postbreak_hold_prior_versions": "fit through preceding season",
        "development_seasons": [2019, 2020, 2021],
        "evaluation_seasons": [2022, 2023, 2024],
        "path_groups": ["love", "middle", "deuce"],
        "base_features": BASE,
        "path_features": PATH,
        "seed": 173,
        "bootstrap_replicates": BOOT,
        "forecast_sha256": original.file_hash(out / "forecasts.csv.gz"),
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    return tables


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=os.environ.get("TENNIS_PBP_DIR"),
        required="TENNIS_PBP_DIR" not in os.environ,
    )
    ap.add_argument("--out", type=Path, default=Path("results/postbreak"))
    args = ap.parse_args()
    run(args.data_dir, args.out)
