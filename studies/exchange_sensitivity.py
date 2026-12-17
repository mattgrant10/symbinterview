"""Timing-only sensitivity using one real 2021 book and development forecasts."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import pandas as pd
from exchange_replay import (
    HERE,
    KEY,
    canonical_books,
    canonical_inputs,
    replay_events,
    summarise,
)

OFFSETS_S = (-120, -60, 0, 60, 120)
DURATIONS_S = (3, 12, 30)
FEES = (0.02, 0.05)


def scenario_clocks(
    audit, forecasts, anchor, interpretation, offset_s, duration_s, ids
):
    """Convert *hypothetical* UTC clock anchor and elapsed-stamp semantics into interval."""
    clock = audit.merge(
        forecasts[[*KEY, "broken", "terminal_point_number", "breaker"]],
        on=KEY,
        suffixes=("_audit", ""),
        validate="one_to_one",
    )
    if (
        not clock.terminal_point_number.eq(clock.terminal_point_number_audit).all()
        or not clock.breaker.eq(clock.breaker_audit).all()
    ):
        raise ValueError("Point ledger and event-clock audit do not agree.")
    start = anchor + pd.Timedelta(seconds=offset_s)
    duration = pd.Timedelta(seconds=duration_s)
    confirmed = start + pd.to_timedelta(clock.terminal_point_vendor_elapsed)
    next_start = start + pd.to_timedelta(clock.next_point_vendor_elapsed)
    if interpretation == "start":
        confirmed += duration
    elif interpretation == "end":
        next_start -= duration
    else:
        raise ValueError("Unknown elapsed-timestamp convention.")
    # Include a modeled score-feed receipt delay, independently of book transport.
    confirmed += pd.Timedelta(milliseconds=500)
    clock["confirmed_at"] = confirmed
    clock["next_point_start_at"] = next_start.where(next_start > confirmed)
    clock["breaker_id"] = clock.breaker.map(ids)
    clock["broken_id"] = clock.broken.map(ids)
    clock["market_type"] = "MATCH_ODDS"
    return clock[
        [
            *KEY,
            "market_type",
            "market_id",
            "breaker",
            "broken",
            "breaker_id",
            "broken_id",
            "confirmed_at",
            "next_point_start_at",
        ]
    ]


def sensitivity(forecasts, audit, book, settlement, metadata):
    sample = forecasts[forecasts.match_id.isin(audit.match_id.unique())].copy()
    if not len(sample) == len(audit) or not sample.year.eq(2021).all():
        raise ValueError(
            "The application covers all breaks of the single audited 2021 final."
        )
    mkt = str(metadata["market_id"])
    ids = {v.casefold(): str(k) for k, v in metadata["runner_map"].items()}
    anchor = pd.to_datetime(
        book.loc[book.in_play.eq(True), "published_at"], utc=True, format="mixed"
    ).min()
    if (
        pd.isna(anchor)
        or book.market_id.nunique() != 1
        or book.market_id.iloc[0] != mkt
    ):
        raise ValueError(
            "One correctly mapped market and an in-play flag are required."
        )
    cases, observed, orders = [], [], []
    placeholder = scenario_clocks(audit, sample, anchor, "start", 0, 3, ids)
    lookup = canonical_books(book, placeholder)
    for delta, end_or_start, dur in product(OFFSETS_S, ("start", "end"), DURATIONS_S):
        clock = scenario_clocks(audit, sample, anchor, end_or_start, delta, dur, ids)
        events = canonical_inputs(sample, clock, settlement, "development")
        for fee in FEES:
            opp, trades = replay_events(events, lookup, fee)
            tag = {
                "anchor_offset_s": delta,
                "vendor_elapsed_marks": end_or_start,
                "assumed_point_duration_s": dur,
                "commission": fee,
            }
            s = summarise(opp, trades)
            for k, metrics in s["policies"].items():
                cases.append(
                    {
                        **tag,
                        "policy": k,
                        "eligible_breaks": s["eligible_quotes"],
                        "fills": metrics["fills"],
                        "risked": metrics["settled_liability"],
                        "conditional_net_units": metrics["net_pnl"],
                    }
                )
            observed.append(opp.assign(**tag))
            if not trades.empty:
                orders.append(trades.assign(**tag))
    return (
        pd.DataFrame(cases),
        pd.concat(observed, ignore_index=True),
        pd.concat(orders, ignore_index=True) if orders else pd.DataFrame(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    base = args.base
    out = args.out or base / "results/exchange"
    out.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(base / "results/postbreak/forecasts.csv.gz")
    source = base / "results/exchange_inputs"
    audit = pd.read_csv(
        base / "tables/clock_audit.csv", dtype={"market_id": str}
    )
    book = pd.read_csv(
        source / "book.csv.gz", dtype={"market_id": str, "runner_id": str}
    )
    settlement = pd.read_csv(
        source / "settlement.csv", dtype={"market_id": str, "winner_runner_id": str}
    )
    metadata = json.loads((source / "book_audit.json").read_text())
    cases, opp, orders = sensitivity(f, audit, book, settlement, metadata)
    cases.to_csv(out / "conditional_scenarios.csv", index=False)
    opp.to_csv(
        out / "conditional_opportunities.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    orders.to_csv(
        out / "conditional_orders.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    unique = opp[opp.commission.eq(0.02) & opp.market_p.notna()]
    bands = unique.groupby([*KEY, "breaker", "break_type"], as_index=False).agg(
        clock_scenarios=("market_p", "count"),
        market_min=("market_p", "min"),
        market_max=("market_p", "max"),
        baseline=("p_match_base", "first"),
        path=("p_match_path", "first"),
    )
    bands.to_csv(out / "conditional_market_ranges.csv", index=False)
    result = cases.groupby(["commission", "policy"]).agg(
        scenarios=("eligible_breaks", "size"),
        minimum_fills=("fills", "min"),
        maximum_fills=("fills", "max"),
        minimum_net=("conditional_net_units", "min"),
        maximum_net=("conditional_net_units", "max"),
    )
    print("\n[4] TIMING SENSITIVITY | 2021 final only, unverified event clocks")
    print(result.round(4).to_string())
    print(
        "Each row summarizes alternative timings for the same match. Returns are conditional scenarios."
    )


if __name__ == "__main__":
    main()
