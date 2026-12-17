"""Reconstruct genuine Betfair ADVANCED two-runner price ladders from the packaged tape.

Times in the raw feed are exchange publication times. The default local arrival time
adds an explicit 500 ms transport assumption. The loader emits blank sides when
no price is observed. No quotes are inferred from trades or the tennis score.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
SOURCE = (
    "https://raw.githubusercontent.com/kito129/betfairHitoricalRawDataConversion/"
    "dd9818409dfc24832a0032eb9f221415960a941a/sample/input/ADVANCED/1.187528277.bz2.json"
)
SHA256 = "58834eed5c6e71fcaff320a0b7df5ea56eaa066fd632ae0bf3a418996356b919"
ARCHIVE = HERE / "data" / "exchange" / "betfair_2021_usopen_final.ndjson.gz"
DEFAULT_OUT = HERE / "results" / "exchange_inputs"
MARKET = "1.187528277"
BOOK_FIELDS = [
    "market_id",
    "published_at",
    "received_at",
    "status",
    "in_play",
    "runner_id",
    "back_odds",
    "back_size",
    "lay_odds",
    "lay_size",
    "bet_delay_s",
    "transport_delay_ms",
    "quote_quality",
]
SETTLEMENT_FIELDS = ["market_id", "settlement", "winner_runner_id"]


def utc_ms(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat(
        timespec="milliseconds"
    )


def reconstruct(raw: bytes, transport_ms: int):
    if transport_ms < 0:
        raise ValueError("The simulated feed delay must be non-negative.")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise ValueError(
            "The input checksum differs from the verified 2021 US Open final source."
        )

    lines = raw.splitlines()
    ladders = {}
    definition = {}
    books = []
    last_pt = -1
    last_md = None
    status_events = []
    opening_terms = None
    for line in lines:
        message = json.loads(line)
        pt = message["pt"]
        if message["op"] != "mcm" or pt <= last_pt:
            raise ValueError(
                "Unexpected operation or out-of-order/duplicate publish time."
            )
        last_pt = pt
        if len(message["mc"]) != 1 or message["mc"][0]["id"] != MARKET:
            raise ValueError(
                "A different market appeared in this single-market archive."
            )
        change = message["mc"][0]
        if change.get("img"):
            ladders.clear()
        if "marketDefinition" in change:
            definition = change["marketDefinition"]
            if (
                definition["marketType"] != "MATCH_ODDS"
                or str(definition["eventTypeId"]) != "2"
            ):
                raise ValueError("Expected tennis MATCH_ODDS.")
            terms = (
                definition["marketBaseRate"],
                {str(r["id"]): r["name"] for r in definition["runners"]},
            )
            if opening_terms is None:
                opening_terms = terms
            if terms != opening_terms:
                raise ValueError(
                    "Runner map or market commission changed during this tape."
                )
            md = (definition["status"], definition["inPlay"], definition["betDelay"])
            if md != last_md:
                status_events.append(
                    {
                        "published_at": utc_ms(pt),
                        "status": md[0],
                        "in_play": md[1],
                        "delay_s": md[2],
                    }
                )
                last_md = md
        for update in change.get("rc", []):
            rid = update["id"]
            sides = ladders.setdefault(rid, {"batb": {}, "batl": {}})
            for side, ladder in sides.items():
                for level, odds, size in update.get(side, []):
                    if level not in (0, 1, 2) or size < 0:
                        raise ValueError("Invalid three-level ladder update.")
                    if size == 0:
                        ladder.pop(level, None)
                    elif odds <= 1:
                        raise ValueError("Unexpected non-decimal price.")
                    else:
                        ladder[level] = (odds, size)

        # Build the snapshot only after all simultaneous updates have been applied.
        # ADVANCED ladder updates are keyed by level; a zero size deletes that level.
        crossed = any(
            0 in side["batb"]
            and 0 in side["batl"]
            and side["batb"][0][0] > side["batl"][0][0]
            for side in ladders.values()
        )
        for r in definition["runners"]:
            rid = r["id"]
            sides = ladders.get(rid, {})
            back, back_qty = sides.get("batb", {}).get(0, (None, None))
            lay, lay_qty = sides.get("batl", {}).get(0, (None, None))
            if crossed:
                # An internally crossed reconstructed book cannot support either runner at this instant.
                back, back_qty, lay, lay_qty = None, None, None, None
            books.append(
                dict(
                    zip(
                        BOOK_FIELDS,
                        [
                            MARKET,
                            utc_ms(pt),
                            utc_ms(pt + transport_ms),
                            definition["status"],
                            definition["inPlay"],
                            rid,
                            back,
                            back_qty,
                            lay,
                            lay_qty,
                            definition["betDelay"],
                            transport_ms,
                            "crossed_excluded" if crossed else "observed",
                        ],
                    )
                )
            )

    winners = [r["id"] for r in definition["runners"] if r["status"] == "WINNER"]
    if definition["status"] != "CLOSED" or len(winners) != 1:
        raise ValueError("Missing official settled match-winner.")
    settlement = {
        "market_id": MARKET,
        "settlement": "SETTLED",
        "winner_runner_id": winners[0],
    }
    live = [b for b in books if b["in_play"] and b["status"] == "OPEN"]
    stats = {
        "market_id": MARKET,
        "event_id": definition["eventId"],
        "event_name": definition["eventName"],
        "source_sha256": digest,
        "raw_bytes": len(raw),
        "market_updates": len(lines),
        "two_runner_snapshot_rows": len(books),
        "open_inplay_runner_rows": len(live),
        "crossed_open_inplay_snapshots_excluded": sum(
            b["quote_quality"] == "crossed_excluded" for b in live
        )
        // 2,
        "open_inplay_rows_showing_back_and_lay": sum(
            b["back_odds"] is not None and b["lay_odds"] is not None for b in live
        ),
        "runner_map": opening_terms[1],
        "settlement": settlement,
        "market_base_rate_pct": opening_terms[0],
        "transport_delay_ms": transport_ms,
        "event_definition_changes": status_events,
        "inplay_delay_seconds": dict(Counter(b["bet_delay_s"] for b in live)),
        "price_provenance": "ADVANCED batb/batl level 0. Prices are shown for the named runner. "
        "Exchange recorded pt in UTC, local received_at estimated as pt plus transport_delay_ms.",
    }
    return books, settlement, stats


def run(raw_path=ARCHIVE, out=DEFAULT_OUT, transport_ms=500, refresh=False):
    if refresh:
        # Refresh is pinned to an immutable commit and the original uncompressed digest.
        with urlopen(SOURCE, timeout=90) as reply:
            raw = reply.read()
    else:
        path = Path(raw_path)
        raw = (
            gzip.decompress(path.read_bytes())
            if path.suffix == ".gz"
            else path.read_bytes()
        )
    rows, settlement, stats = reconstruct(raw, transport_ms)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "book.csv.gz.tmp"
    with (
        temp.open("wb") as data,
        gzip.GzipFile(filename="", mode="wb", fileobj=data, mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as dest,
    ):
        writer = csv.DictWriter(dest, BOOK_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(folder / "book.csv.gz")
    with (folder / "settlement.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, SETTLEMENT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerow(settlement)
    (folder / "book_audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--transport-ms", type=int, default=500)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download from the hash-pinned public Git source.",
    )
    args = parser.parse_args(argv)
    stats = run(args.raw, args.out, args.transport_ms, args.refresh)
    print("Betfair ADVANCED: 2021 US Open men's final")
    for field in (
        "market_updates",
        "two_runner_snapshot_rows",
        "open_inplay_runner_rows",
        "open_inplay_rows_showing_back_and_lay",
        "transport_delay_ms",
    ):
        print(f"  {field:36s} {stats[field]:>8,}")
    print(
        f"  winning_runner                       {stats['runner_map'][str(stats['settlement']['winner_runner_id'])]}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
