"""Post-break MATCH_ODDS replay at fixed 1-unit maximum liability per match and model."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["match_id", "set_no", "game_no"]
MODEL = {"baseline": "p_match_base", "path": "p_match_path"}
COST = 0.02
MIN_EDGE = 0.02
RISK = 1.0
ORDER_LATENCY = pd.Timedelta(milliseconds=500)
MAX_AGE = pd.Timedelta(seconds=2)
MAX_WAIT = pd.Timedelta(seconds=15)
FIRST_TEST_YEAR = 2022
SIDES = ["back_odds", "back_size", "lay_odds", "lay_size"]


@dataclass
class Book:
    local: pd.DataFrame
    venue: pd.DataFrame


def evaluation_rows(frame, sample):
    if sample == "development":
        return frame[frame.year.between(2019, FIRST_TEST_YEAR - 1)].copy()
    if sample == "test":
        return frame[frame.year >= FIRST_TEST_YEAR].copy()
    raise ValueError("Choose test or development.")


def required(df, cols, label, nullable=()):
    missing = set(cols).difference(df.columns)
    if missing:
        raise ValueError(f"{label} missing columns {sorted(missing)}")
    must_exist = [c for c in cols if c not in nullable]
    if df[must_exist].isna().any().any():
        raise ValueError(f"{label} contains a missing required value")


def utc(values):
    values = values.astype("string")
    supplied = values.dropna()
    if not supplied.str.contains(r"(?:Z|[+-]\d\d:\d\d)$", regex=True).all():
        raise ValueError("Supply explicit timezone offsets on independent feed clocks.")
    return pd.to_datetime(values, utc=True, format="mixed", errors="raise")


def canonical_books(books, clocks):
    cols = [
        "market_id",
        "runner_id",
        "received_at",
        "published_at",
        "status",
        "in_play",
        "bet_delay_s",
        *SIDES,
    ]
    required(books, cols, "books", nullable=SIDES)
    b = books.copy()
    b["received_at"] = utc(b.received_at)
    b["published_at"] = utc(b.published_at)
    if (b.received_at < b.published_at).any():
        raise ValueError("A book cannot arrive before exchange publication.")
    if (
        b.duplicated(["market_id", "published_at", "runner_id"]).any()
        or b.duplicated(["market_id", "received_at", "runner_id"]).any()
    ):
        raise ValueError("Ambiguous runner snapshot at the same timestamp.")
    if not b.status.isin(["OPEN", "SUSPENDED", "CLOSED"]).all():
        raise ValueError("Unsupported market status.")
    values = (
        b.in_play.astype(str)
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
    if values.isna().any():
        raise ValueError("Unknown in-play flag.")
    b["in_play"] = values.astype(bool)
    for c in [*SIDES, "bet_delay_s"]:
        b[c] = pd.to_numeric(b[c], errors="raise")
        available = b[c].dropna()
        if not np.isfinite(available).all() or (available < 0).any():
            raise ValueError(f"Invalid {c}")
        if c.endswith("odds") and (available <= 1).any():
            raise ValueError("All supplied decimal odds must exceed one.")
    # Retain the snapshot to prevent an as-of lookup from skipping a bad state
    # and reviving a stale earlier price. Quarantine both sides of the market.
    crossed = (
        b.back_odds.gt(b.lay_odds)
        .groupby([b.market_id, b.received_at])
        .transform("any")
    )
    b["valid_book"] = ~crossed
    b.loc[crossed, SIDES] = np.nan
    grouped = b.groupby(["market_id", "received_at"])
    if (
        not grouped.size().eq(2).all()
        or not grouped[["status", "in_play", "bet_delay_s", "published_at"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    ):
        raise ValueError(
            "Each full snapshot needs two runners and consistent market state."
        )
    runner_sets = b.groupby("market_id").runner_id.agg(frozenset)
    if not runner_sets.map(len).eq(2).all():
        raise ValueError("Only two-runner match markets are supported.")
    for row in (
        clocks[["market_id", "breaker_id", "broken_id"]].drop_duplicates().itertuples()
    ):
        if row.market_id in runner_sets and runner_sets[row.market_id] != {
            row.breaker_id,
            row.broken_id,
        }:
            raise ValueError("Clock-to-book runner mapping mismatch.")
    return {
        k: Book(
            g.set_index("received_at").sort_index(),
            g.set_index("published_at").sort_index(),
        )
        for k, g in b.groupby(["market_id", "runner_id"])
    }


def canonical_inputs(forecasts, clocks, settlements, sample):
    required(
        forecasts,
        [*KEY, "year", "breaker", "broken", "break_type", *MODEL.values(), "y_match"],
        "forecasts",
        nullable=["y_match"],
    )
    test = evaluation_rows(forecasts, sample)
    if (
        test.duplicated(KEY).any()
        or not test[list(MODEL.values())]
        .apply(lambda p: p.between(0, 1, inclusive="neither").all())
        .all()
    ):
        raise ValueError("Ambiguous event keys or invalid forecast probabilities.")
    if not test.y_match.dropna().isin([0, 1]).all():
        raise ValueError("y_match must be 0, 1 or missing.")
    clock_cols = [
        *KEY,
        "market_id",
        "market_type",
        "breaker",
        "broken",
        "breaker_id",
        "broken_id",
        "confirmed_at",
        "next_point_start_at",
    ]
    required(
        clocks, clock_cols, "clocks", nullable=["confirmed_at", "next_point_start_at"]
    )
    c = clocks.copy()
    if c.duplicated(KEY).any() or not c.market_type.eq("MATCH_ODDS").all():
        raise ValueError("Require at most one MATCH_ODDS mapping per break.")
    if (
        not c.groupby("match_id").market_id.nunique().eq(1).all()
        or not c.groupby("market_id").match_id.nunique().eq(1).all()
    ):
        raise ValueError("Market-to-match mapping must be one-to-one.")
    if c.breaker.eq(c.broken).any() or c.breaker_id.eq(c.broken_id).any():
        raise ValueError("Runner identities coincide.")
    runner_names = pd.concat(
        [
            c[["market_id", "breaker", "breaker_id"]].set_axis(
                ["market_id", "player", "runner"], axis=1
            ),
            c[["market_id", "broken", "broken_id"]].set_axis(
                ["market_id", "player", "runner"], axis=1
            ),
        ]
    )
    if (runner_names.groupby(["market_id", "player"]).runner.nunique() > 1).any() or (
        runner_names.groupby(["market_id", "runner"]).player.nunique() > 1
    ).any():
        raise ValueError(
            "Player and exchange runner identifiers disagree across events."
        )
    for col in ["confirmed_at", "next_point_start_at", "game_started_at"]:
        c[col] = (
            utc(c[col])
            if col in c
            else pd.to_datetime(pd.Series(pd.NaT, index=c.index), utc=True)
        )
    if (c.confirmed_at >= c.next_point_start_at).any() or (
        c.game_started_at >= c.confirmed_at
    ).any():
        raise ValueError("Event clocks contradict play order.")
    ordered = c.dropna(subset=["confirmed_at"]).sort_values(KEY)
    if ordered.groupby("match_id").confirmed_at.diff().le(pd.Timedelta(0)).any():
        raise ValueError("Break confirmations violate tennis game order.")
    required(
        settlements,
        ["market_id", "settlement", "winner_runner_id"],
        "settlements",
        nullable=["winner_runner_id"],
    )
    s = settlements.copy()
    if (
        s.market_id.duplicated().any()
        or not s.settlement.isin(["SETTLED", "VOID", "UNSETTLED"]).all()
    ):
        raise ValueError("Invalid market settlement data.")
    if set(c.market_id) - set(s.market_id):
        raise ValueError(
            "Provide a settlement status for every mapped market (UNSETTLED is permitted)."
        )
    if s.loc[s.settlement.eq("SETTLED"), "winner_runner_id"].isna().any():
        raise ValueError("Settled markets require a winner.")
    joined = test.merge(
        c, on=KEY, how="left", suffixes=("", "_map"), validate="one_to_one"
    )
    mapped = joined.market_id.notna()
    if (joined.loc[mapped, "breaker"] != joined.loc[mapped, "breaker_map"]).any() or (
        joined.loc[mapped, "broken"] != joined.loc[mapped, "broken_map"]
    ).any():
        raise ValueError(
            "Model and independent clock source identify different players."
        )
    if (
        not joined.loc[mapped & joined.confirmed_at.notna(), "year"]
        .eq(joined.loc[mapped & joined.confirmed_at.notna(), "confirmed_at"].dt.year)
        .all()
    ):
        raise ValueError("Clock date falls outside the match season.")
    events = joined.merge(s, on="market_id", how="left", validate="many_to_one")
    known = events.settlement.eq("SETTLED")
    wins = events.winner_runner_id.eq(events.breaker_id)
    if (known & ~(wins | events.winner_runner_id.eq(events.broken_id))).any():
        raise ValueError("Exchange winner is absent from match mapping.")
    if (known & events.y_match.notna() & wins.ne(events.y_match)).any():
        raise ValueError("Official settlement and known sporting outcome disagree.")
    return events


def mid_probability(row):
    if (
        pd.isna(row.back_odds)
        or pd.isna(row.lay_odds)
        or not (row.back_size > 0 and row.lay_size > 0)
    ):
        return np.nan
    return (1 / row.back_odds + 1 / row.lay_odds) / 2


def at_or_before(book, when):
    i = book.index.searchsorted(when, side="right") - 1
    if i < 0 or when - book.index[i] > MAX_AGE:
        return None
    row = book.iloc[i]
    return row if row.status == "OPEN" and row.in_play else None


def observe(event, book):
    record = {
        "quote_status": "no_mapping",
        "market_p": np.nan,
        "pre_game_market_p": np.nan,
        "signal_at": pd.NaT,
        "price_change": np.nan,
    }
    if pd.isna(event.market_id):
        return record, None
    if pd.isna(event.confirmed_at) or pd.isna(event.next_point_start_at):
        record["quote_status"] = "unverified_event_clock"
        return record, None
    if book is None:
        record["quote_status"] = "no_book"
        return record, None
    # We wait for the first newly published open snapshot after the event as known locally.
    # A simultaneous event/quote has no verifiable ordering and is excluded.
    book = book.local
    start = book.index.searchsorted(event.confirmed_at, side="right")
    stop = book.index.searchsorted(event.confirmed_at + MAX_WAIT, side="right")
    window = book.iloc[start:stop]
    opened = window[
        window.status.eq("OPEN")
        & window.in_play
        & (window.published_at > event.confirmed_at)
    ]
    if opened.empty:
        record["quote_status"] = "no_open_update"
        return record, None
    quote = opened.iloc[0]
    if quote.name - quote.published_at > MAX_AGE:
        record["quote_status"] = "stale_quote_on_receipt"
        return record, None
    if quote.name >= event.next_point_start_at:
        record["quote_status"] = "next_point_started"
        return record, None
    record.update(signal_at=quote.name, market_p=mid_probability(quote))
    if not pd.isna(event.game_started_at):
        before = at_or_before(book, event.game_started_at - pd.Timedelta(nanoseconds=1))
        if before is not None:
            record["pre_game_market_p"] = mid_probability(before)
            record["price_change"] = record["market_p"] - record["pre_game_market_p"]
    if pd.isna(record["market_p"]):
        record["quote_status"] = "no_two_sided_price"
        return record, None
    record["quote_status"] = "eligible"
    return record, quote


def net_edges(p, quote, fee=COST):
    # Per unit of maximum loss. A lay wins the opposing stake on a breaker loss.
    return {
        "BACK": p * (quote.back_odds - 1) * (1 - fee) - (1 - p),
        "LAY": (1 - p) * (1 - fee) / (quote.lay_odds - 1) - p,
    }


def send_order(p, quote, book, next_start, fee=COST):
    edges = net_edges(p, quote, fee)
    side = max(edges, key=edges.get)
    is_back = side == "BACK"
    limit = quote.back_odds if is_back else quote.lay_odds
    stake = RISK if is_back else RISK / (limit - 1)
    order = {
        "order_status": "below_threshold",
        "side": side,
        "signal_ev": edges[side],
        "limit_odds": limit,
        "arrival_at": pd.NaT,
        "fill_odds": np.nan,
        "matched_stake": 0.0,
        "liability": 0.0,
    }
    if edges[side] < MIN_EDGE:
        return order
    size = quote.back_size if is_back else quote.lay_size
    if pd.isna(size) or size < stake:
        order["order_status"] = "insufficient_signal_depth"
        return order
    arrival = (
        quote.name + pd.Timedelta(seconds=float(quote.bet_delay_s)) + ORDER_LATENCY
    )
    order["arrival_at"] = arrival
    if arrival >= next_start:
        order["order_status"] = "too_late"
        return order
    book = book.venue
    lo = book.index.searchsorted(quote.published_at, side="right")
    hi = book.index.searchsorted(arrival, side="right")
    during = book.iloc[lo:hi]
    if (
        ~during.valid_book
        | during.status.ne("OPEN")
        | ~during.in_play
        | during.bet_delay_s.ne(quote.bet_delay_s)
    ).any():
        order["order_status"] = "state_changed_in_delay"
        return order
    tick = at_or_before(book, arrival)
    if tick is None:
        order["order_status"] = "stale_or_closed_at_arrival"
        return order
    price = tick.back_odds if is_back else tick.lay_odds
    avail = tick.back_size if is_back else tick.lay_size
    if (
        pd.isna(price)
        or pd.isna(avail)
        or avail < stake
        or (price < limit if is_back else price > limit)
    ):
        order["order_status"] = "limit_or_depth_failed"
        return order
    order.update(
        order_status="filled",
        fill_odds=price,
        matched_stake=stake,
        liability=stake if is_back else stake * (price - 1),
    )
    return order


def settle(order, status, breaker_won, fee=COST):
    if order["order_status"] != "filled":
        return 0.0, 0.0, 0.0
    if status == "VOID":
        return 0.0, 0.0, 0.0
    if status == "UNSETTLED":
        return np.nan, np.nan, np.nan
    stake = order["matched_stake"]
    backed = stake * (order["fill_odds"] - 1) if breaker_won else -stake
    gross = backed if order["side"] == "BACK" else -backed
    commission = max(0.0, gross) * fee
    return gross, commission, gross - commission


def replay(forecasts, clocks, books, settlements, sample="test", fee=COST):
    if not 0 <= fee < 1:
        raise ValueError("Invalid commission.")
    events = canonical_inputs(forecasts, clocks, settlements, sample)
    return replay_events(events, canonical_books(books, clocks), fee)


def replay_events(events, lookup, fee):
    opportunities, orders = [], []
    exposed = {k: set() for k in MODEL}
    for e in events.sort_values(
        ["confirmed_at", *KEY], na_position="last"
    ).itertuples():
        book = lookup.get((e.market_id, e.breaker_id))
        obs, quote = observe(e, book)
        fixed = {
            k: getattr(e, k)
            for k in [
                *KEY,
                "year",
                "breaker",
                "broken",
                "break_type",
                "market_id",
                "confirmed_at",
                "next_point_start_at",
                "settlement",
                *MODEL.values(),
            ]
        }
        truth = (
            float(e.winner_runner_id == e.breaker_id)
            if pd.notna(e.settlement) and e.settlement == "SETTLED"
            else np.nan
        )
        opportunities.append({**fixed, **obs, "outcome": truth})
        if quote is None:
            continue
        for policy, probability in MODEL.items():
            if e.market_id in exposed[policy]:
                orders.append(
                    {
                        **fixed,
                        "policy": policy,
                        "order_status": "already_exposed",
                        "signal_at": quote.name,
                        "liability": 0.0,
                        "net_pnl": 0.0,
                    }
                )
                continue
            order = send_order(
                getattr(e, probability), quote, book, e.next_point_start_at, fee
            )
            if order["order_status"] == "filled":
                exposed[policy].add(e.market_id)
            gross, commission, net = settle(order, e.settlement, truth == 1, fee)
            orders.append(
                {
                    **fixed,
                    "policy": policy,
                    "signal_at": quote.name,
                    **order,
                    "same_side_baseline_ev": net_edges(e.p_match_base, quote, fee)[
                        order["side"]
                    ],
                    "gross_pnl": gross,
                    "commission": commission,
                    "net_pnl": net,
                }
            )
    return pd.DataFrame(opportunities), pd.DataFrame(orders)


def summarise(opps, orders):
    summary = {
        "evaluation_breaks": len(opps),
        "mapped_breaks": 0,
        "eligible_quotes": 0,
        "matched_comparison_games": 0,
        "quote_status": {},
        "policies": {},
        "price_reaction": [],
    }
    if opps.empty:
        return summary
    summary.update(
        mapped_breaks=int(opps.market_id.notna().sum()),
        eligible_quotes=int(opps.quote_status.eq("eligible").sum()),
        quote_status=opps.quote_status.value_counts().to_dict(),
    )
    paired = opps[opps.quote_status.eq("eligible") & opps.outcome.notna()]
    summary["matched_comparison_games"] = len(paired)
    for kind, g in paired.groupby("break_type"):
        item = {
            "break_type": kind,
            "n_breaks": len(g),
            "n_matches": g.match_id.nunique(),
            "mean_market_minus_score_model": float(
                (g.market_p - g.p_match_base).mean()
            ),
            "mean_market_minus_outcome": float((g.market_p - g.outcome).mean()),
            "mean_open_to_postbreak_move": float(g.price_change.mean())
            if g.price_change.notna().any()
            else None,
            "n_measured_moves": int(g.price_change.notna().sum()),
        }
        for method in ["market_p", *MODEL.values()]:
            p = g[method].clip(1e-12, 1 - 1e-12)
            item[method + "_log_loss"] = float(
                -(g.outcome * np.log(p) + (1 - g.outcome) * np.log1p(-p)).mean()
            )
        summary["price_reaction"].append(item)
    for policy in MODEL:
        subset = orders[orders.policy.eq(policy)] if not orders.empty else orders
        fills = subset[subset.order_status.eq("filled")] if len(subset) else subset
        active = fills[fills.settlement.eq("SETTLED")] if len(fills) else fills
        complete = len(fills) > 0 and not fills.settlement.eq("UNSETTLED").any()
        net = float(fills.net_pnl.sum()) if complete else None
        at_risk = float(active.liability.sum()) if len(active) else 0.0
        summary["policies"][policy] = {
            "fills": len(fills),
            "settled": len(active),
            "settled_liability": at_risk,
            "net_pnl": net,
            "return_on_liability": net / at_risk
            if net is not None and at_risk
            else None,
            "order_status": subset.order_status.value_counts().to_dict()
            if len(subset)
            else {},
        }
    return summary


def verified_clock_map(audit_path, metadata_path, forecasts):
    """Construct identities from the audited final. Only approved clock pairs may be populated."""
    audit = pd.read_csv(audit_path, dtype={"market_id": str})
    metadata = json.loads(metadata_path.read_text())
    data = audit.merge(
        forecasts[[*KEY, "breaker", "broken", "terminal_point_number"]],
        on=KEY,
        suffixes=("_audit", ""),
        validate="one_to_one",
    )
    if (
        len(data) != len(audit)
        or not data.breaker.eq(data.breaker_audit).all()
        or not data.terminal_point_number.eq(data.terminal_point_number_audit).all()
    ):
        raise ValueError("Audited break identity is inconsistent with forecasts.")
    if not data.market_id.eq(str(metadata["market_id"])).all():
        raise ValueError("Archived market identity does not match game clock audit.")
    ids = {name.casefold(): str(key) for key, name in metadata["runner_map"].items()}
    for side in ["breaker", "broken"]:
        data[side + "_id"] = data[side].map(ids)
    eligible = data.execution_eligible.astype(str).str.lower().eq("true")
    data["confirmed_at"] = data.verified_ready_at.where(eligible)
    data["next_point_start_at"] = data.verified_next_first_serve_lower_bound.where(
        eligible
    )
    if data.loc[eligible, ["confirmed_at", "next_point_start_at"]].isna().any().any():
        raise ValueError("Eligibility requires two verified clocks.")
    data["market_type"] = "MATCH_ODDS"
    return data[
        [
            *KEY,
            "market_id",
            "market_type",
            "breaker",
            "broken",
            "breaker_id",
            "broken_id",
            "confirmed_at",
            "next_point_start_at",
        ]
    ]


def load_inputs(forecast_path, clocks, books, settlements, sample="test", fee=COST):
    if not forecast_path.is_file():
        raise FileNotFoundError(
            f"Run the post-break forecast step first: {forecast_path}"
        )
    f = pd.read_csv(forecast_path)
    expected = [clocks, books, settlements]
    if not all(p.is_file() for p in expected):
        years = evaluation_rows(f, sample)
        return (
            None,
            None,
            {
                "status": "NO_VERIFIED_EXCHANGE_REPLAY",
                "evaluation_breaks": len(years),
                "evaluation_matches": years.match_id.nunique(),
                "mapped_breaks": None,
                "eligible_quotes": None,
                "net_pnl": None,
                "return_on_liability": None,
                "missing_inputs": [p.name for p in expected if not p.is_file()],
            },
        )
    ids = {
        "market_id": "string",
        "runner_id": "string",
        "breaker_id": "string",
        "broken_id": "string",
        "winner_runner_id": "string",
    }
    frames = [pd.read_csv(p, dtype=ids) for p in expected]
    opp, orders = replay(f, *frames, sample=sample, fee=fee)
    summary = summarise(opp, orders)
    summary["evaluation_matches"] = evaluation_rows(f, sample).match_id.nunique()
    summary["price_markets_in_package"] = int(frames[1].market_id.nunique())
    summary["price_book_rows"] = len(frames[1])
    summary["status"] = (
        "REPLAYED" if summary["eligible_quotes"] else "NO_ELIGIBLE_QUOTE"
    )
    return opp, orders, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--forecasts", type=Path, default=HERE / "results/postbreak/forecasts.csv.gz"
    )
    parser.add_argument("--sample", choices=["test", "development"], default="test")
    parser.add_argument("--commission", type=float, default=COST)
    parser.add_argument(
        "--clocks",
        type=Path,
        default=None,
        help="Canonical independent clocks CSV. Default rebuilds the supplied clock audit.",
    )
    parser.add_argument(
        "--clock-audit",
        type=Path,
        default=HERE / "tables/clock_audit.csv",
    )
    parser.add_argument(
        "--book-audit",
        type=Path,
        default=HERE / "results/exchange_inputs/book_audit.json",
    )
    parser.add_argument(
        "--books", type=Path, default=HERE / "results/exchange_inputs/book.csv.gz"
    )
    parser.add_argument(
        "--settlements",
        type=Path,
        default=HERE / "results/exchange_inputs/settlement.csv",
    )
    parser.add_argument("--out", type=Path, default=HERE / "results/exchange")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.clocks is None:
        args.clocks = args.out / "verified_clocks.csv"
        if args.clock_audit.is_file() and args.book_audit.is_file():
            verified_clock_map(
                args.clock_audit, args.book_audit, pd.read_csv(args.forecasts)
            ).to_csv(args.clocks, index=False)
        elif args.clocks.exists():
            raise FileNotFoundError(
                "Cannot rebuild clock audit from missing source. Supply --clocks explicitly."
            )
    opportunities, orders, summary = load_inputs(
        args.forecasts,
        args.clocks,
        args.books,
        args.settlements,
        args.sample,
        args.commission,
    )
    summary.update(
        sample=args.sample,
        commission=args.commission,
        net_ev_hurdle=MIN_EDGE,
        max_liability=RISK,
        order_latency_ms=500,
        max_quote_age_s=2,
        max_wait_s=15,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("opportunities.csv.gz", opportunities),
        ("orders.csv.gz", orders),
    ]:
        path = args.out / name
        if frame is not None and not frame.empty:
            frame.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
        elif path.is_file():
            path.unlink()
    input_files = [args.forecasts, args.clocks, args.books, args.settlements]
    summary["input_sha256"] = {}
    for p in input_files:
        if p.is_file():
            with p.open("rb") as f:
                summary["input_sha256"][p.name] = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print("\n[1] MATCH ODDS | Book and clock coverage")
    print(
        pd.DataFrame(
            [
                {
                    "status": summary["status"],
                    "breaks": summary["evaluation_breaks"],
                    "eligible_quotes": summary.get("eligible_quotes"),
                }
            ]
        ).to_string(index=False, na_rep="unavailable")
    )
    print("\n[2] MARKET REACTION | Matched break events")
    print(
        pd.DataFrame(summary.get("price_reaction", [])).round(4).to_string(index=False)
        if summary.get("price_reaction")
        else "No verified market comparison."
    )
    print("\n[3] EXECUTION | At most one filled position per match and policy")
    print(
        pd.DataFrame(summary["policies"])
        .T.drop(columns="order_status")
        .round(4)
        .to_string()
        if summary.get("policies")
        else "No measured exchange profit or return."
    )


if __name__ == "__main__":
    main()
