"""Replay flat-stake limit back orders on timestamped two-runner game-winner books."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hold_backtest import (
    COMMISSION,
    EDGE,
    FIRST_TEST,
    KEY,
    LAST_YEAR,
    file_hash,
    point_loss,
)

STAKE = 1.0
LATENCY = pd.Timedelta(seconds=5)
MAX_AGE = pd.Timedelta(seconds=2)
CLOCKS = ["ready_at", "decision_at", "first_serve_at"]
BOOK = ["back_hold", "back_break", "hold_size"]


def require_columns(frame, cols, label):
    missing = set(cols).difference(frame.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")
    if frame[cols].isna().any().any():
        raise ValueError(f"{label}: required field is missing")


def utc(series):
    # Refuse ambiguous local/naive clocks.
    if not series.astype(str).str.contains(r"(?:Z|[+-]\d\d:\d\d)$", regex=True).all():
        raise ValueError("Each timestamp must have an explicit UTC offset.")
    return pd.to_datetime(series, utc=True, format="mixed", errors="raise")


def latest(book, ts):
    if book is None:
        return None
    pos = book.index.searchsorted(ts, side="right") - 1
    if pos < 0 or ts - book.index[pos] > MAX_AGE:
        return None
    row = book.iloc[pos]
    if row.status != "OPEN":
        return None
    return row


def order(p, book, decision, first_serve):
    """Set the limit from the signal snapshot only. Check the book again on arrival."""
    row = {
        "order_status": "no_live_quote",
        "market_p": np.nan,
        "limit_odds": np.nan,
        "signal_ev": np.nan,
        "fill_odds": np.nan,
        "stake": 0.0,
    }
    signal = latest(book, decision)
    if signal is None or pd.isna(signal.back_hold) or signal.back_hold <= 1:
        return row
    odds = signal.back_hold
    if pd.notna(signal.back_break) and signal.back_break > 1:
        row["market_p"] = (1 / odds) / (1 / odds + 1 / signal.back_break)
    ev = p * (1 + (odds - 1) * (1 - COMMISSION)) - 1
    row.update(signal_ev=ev, limit_odds=odds)
    if ev < EDGE:
        row["order_status"] = "below_threshold"
        return row
    if pd.isna(signal.hold_size) or signal.hold_size < STAKE:
        row["order_status"] = "insufficient_signal_size"
        return row
    arrival = decision + LATENCY
    if arrival >= first_serve:
        row["order_status"] = "too_late"
        return row
    intervening = book.loc[(book.index > decision) & (book.index <= arrival)]
    if intervening.status.ne("OPEN").any():
        row["order_status"] = "suspension_during_delay"
        return row
    fill = latest(book, arrival)
    if fill is None or pd.isna(fill.back_hold) or pd.isna(fill.hold_size):
        row["order_status"] = "no_live_fill"
    elif fill.back_hold < odds or fill.hold_size < STAKE:
        row["order_status"] = "limit_or_size_failed"
    else:
        row.update(order_status="filled", fill_odds=fill.back_hold, stake=STAKE)
    return row


def replay(forecasts, markets, quotes):
    markets, quotes = markets.copy(), quotes.copy()
    require_columns(
        forecasts, [*KEY, "server", "receiver", "year", "live"], "forecasts"
    )
    if "held" not in forecasts:
        raise ValueError(
            "Forecasts require a held column; unknown labels may be blank."
        )
    require_columns(
        markets,
        [*KEY, "server", "receiver", "market_id", "market_type", "settlement", *CLOCKS],
        "markets",
    )
    require_columns(quotes, ["market_id", "received_at", "status"], "quotes")
    if not all(col in quotes for col in BOOK):
        raise ValueError(
            f"Expected quote fields {BOOK}; unavailable sides/sizes can be blank."
        )
    if markets.empty:
        raise ValueError("Empty market manifest.")
    if (
        markets.duplicated(KEY).any()
        or markets.market_id.duplicated().any()
        or forecasts.duplicated(KEY).any()
    ):
        raise ValueError(
            "Require one unique market per game and one forecast per game."
        )
    if (
        not markets.market_type.eq("GAME_WINNER").all()
        or not markets.settlement.isin(["HOLD", "BREAK", "VOID", "UNSETTLED"]).all()
    ):
        raise ValueError("Unknown market type or settlement status.")
    if not quotes.status.isin(["OPEN", "SUSPENDED", "CLOSED"]).all():
        raise ValueError("Unknown book status.")
    if set(quotes.market_id) - set(markets.market_id):
        raise ValueError("Book contains market IDs absent from market manifest.")
    for col in CLOCKS:
        markets[col] = utc(markets[col])
    if not (
        (markets.ready_at <= markets.decision_at)
        & (markets.decision_at < markets.first_serve_at)
    ).all():
        raise ValueError(
            "Forecast-ready, decision and first-serve times are out of order."
        )
    # Keep decisions on a predetermined clock. Settlement and first-serve timestamps
    # never select a quote or set the limit. first_serve_at bounds fill eligibility.
    if not markets.ready_at.eq(markets.decision_at).all():
        raise ValueError(
            "Protocol submits at the first recorded forecast-ready instant."
        )
    market_year = pd.to_numeric(markets.match_id.str.split("-").str[0], errors="raise")
    if not (
        markets.ready_at.dt.year.eq(market_year)
        & market_year.between(FIRST_TEST, LAST_YEAR)
    ).all():
        raise ValueError("Market timestamps must match the held-out match season.")
    quotes["received_at"] = utc(quotes.received_at)
    if quotes.duplicated(["market_id", "received_at"]).any():
        raise ValueError("Duplicate quote timestamp is ambiguous.")
    for col in BOOK:
        quotes[col] = pd.to_numeric(quotes[col], errors="raise")
        values = quotes[col].dropna()
        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (col != "hold_size" and (values <= 1).any())
        ):
            raise ValueError(f"Invalid {col}. Use blank for absent quotes.")
    lookup = {
        k: g.set_index("received_at").sort_index()
        for k, g in quotes.groupby("market_id")
    }
    test = forecasts[forecasts.year.between(FIRST_TEST, LAST_YEAR)]
    if not (
        test.live.between(0, 1, inclusive="neither").all()
        and test.held.dropna().isin([0, 1]).all()
    ):
        raise ValueError("Invalid historical probabilities or labels.")
    events = markets.merge(
        test[[*KEY, "server", "receiver", "live", "held"]],
        on=KEY,
        how="left",
        validate="one_to_one",
        suffixes=("", "_forecast"),
    )
    ledger = []
    for event in events.sort_values(["decision_at", "market_id"]).itertuples():
        record = {
            key: getattr(event, key)
            for key in [
                *KEY,
                "market_id",
                "server",
                "receiver",
                "decision_at",
                "settlement",
                "live",
                "held",
            ]
        }
        if pd.isna(event.live):
            ledger.append(
                dict(
                    record,
                    order_status="no_eligible_forecast",
                    stake=0.0,
                    net_pnl=np.nan,
                )
            )
            continue
        if (event.server, event.receiver) != (
            event.server_forecast,
            event.receiver_forecast,
        ):
            raise ValueError(f"Runner mapping mismatch for {event.market_id}")
        result = order(
            event.live,
            lookup.get(event.market_id),
            event.decision_at,
            event.first_serve_at,
        )
        if (
            pd.notna(event.held)
            and event.settlement in ("HOLD", "BREAK")
            and int(event.settlement == "HOLD") != event.held
        ):
            raise ValueError(
                f"Settlement disagrees with point data for {event.market_id}"
            )
        net = 0.0
        if result["order_status"] == "filled":
            net = {
                "HOLD": STAKE * (result["fill_odds"] - 1) * (1 - COMMISSION),
                "BREAK": -STAKE,
                "VOID": 0.0,
                "UNSETTLED": np.nan,
            }[event.settlement]
        ledger.append(dict(record, **result, net_pnl=net))
    ledger = pd.DataFrame(ledger).reindex(
        columns=[
            *KEY,
            "market_id",
            "server",
            "receiver",
            "decision_at",
            "settlement",
            "live",
            "held",
            "market_p",
            "limit_odds",
            "signal_ev",
            "order_status",
            "fill_odds",
            "stake",
            "net_pnl",
        ]
    )
    action = ledger[ledger.order_status == "filled"]
    settled = action[action.settlement.isin(["HOLD", "BREAK"])]
    complete = not action.settlement.eq("UNSETTLED").any()
    compared = ledger[
        ledger.market_p.notna() & ledger.settlement.isin(["HOLD", "BREAK"])
    ]
    summary = {
        "test_forecasts": len(test),
        "mapped_markets": len(ledger),
        "mapped_eligible_games": int(ledger.live.notna().sum()),
        "status_counts": ledger.order_status.value_counts().to_dict(),
        "fills": len(action),
        "voids": int(action.settlement.eq("VOID").sum()),
        "unsettled": int(action.settlement.eq("UNSETTLED").sum()),
        "settled_at_risk_stake": float(settled.stake.sum()),
        "net_pnl_units": float(action.net_pnl.sum())
        if complete and len(action)
        else None,
        "net_roi": float(settled.net_pnl.sum() / settled.stake.sum())
        if complete and len(settled)
        else None,
        "paired_market_games": len(compared),
    }
    if len(compared):
        for name in ["market_p", "live"]:
            truth = compared.settlement.eq("HOLD").astype(int)
            summary[name + "_paired_log_loss"] = float(
                point_loss(compared[name], truth).mean()
            )
            summary[name + "_paired_brier"] = float(
                ((compared[name] - truth) ** 2).mean()
            )
    return ledger, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["forecasts", "markets", "quotes", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    ledger, summary = replay(
        pd.read_csv(args.forecasts),
        pd.read_csv(args.markets, dtype={"market_id": str}),
        pd.read_csv(args.quotes, dtype={"market_id": str}),
    )
    summary["input_sha256"] = {
        k: file_hash(getattr(args, k)) for k in ["forecasts", "markets", "quotes"]
    }
    args.out.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(args.out / "trade_ledger.csv", index=False)
    (args.out / "trade_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
