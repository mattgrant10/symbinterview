"""Causal and execution regression tests. Fixtures never contribute to empirical scores."""

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from hold_backtest import (
    KEY,
    LIVE,
    decode_game,
    is_tiebreak,
    opening_server,
    predict_fold,
    read_games,
    season_features,
)
from replay_markets import replay


def raw(sequence, start=1, server=1):
    return [
        {
            "PointNumber": str(i),
            "PointWinner": str(w),
            "PointServer": str(server),
            "GameWinner": "0",
        }
        for i, w in enumerate(sequence, start)
    ]


def game_history():
    rows = []
    for year in [2011, 2012, 2013, 2014]:
        for m in range(3):
            for g in range(1, 9):
                server, receiver = ("a", "b") if g % 2 else ("b", "a")
                held = int((g + m + year) % 4 != 0)
                rows.append(
                    {
                        "year": year,
                        "match_id": f"{year}-usopen-110{m}",
                        "set_no": 1,
                        "game_no": g,
                        "server": server,
                        "receiver": receiver,
                        "held": held,
                        "points": 5,
                        "serve_points_won": 4 if held else 1,
                        "slam": "usopen",
                        "surface": "hard",
                        "tour": "men",
                    }
                )
    return pd.DataFrame(rows)


class GameTests(unittest.TestCase):
    def test_deuce_and_terminal_cross_check(self):
        rows = raw([1, 2, 1, 2, 1, 2, 2, 1, 1, 1])
        self.assertEqual(decode_game(rows, 0)[0], (1, 1, 6, 10))
        rows[-1]["GameWinner"] = "2"
        self.assertEqual(decode_game(rows, 0)[1], "conflicting_winner")

    def test_missing_duplicate_and_retirement(self):
        rows = raw([2, 2, 2, 2])
        self.assertEqual(decode_game(rows, 0)[0], (1, 0, 0, 4))
        self.assertIsNone(decode_game(rows[:3], 0)[0])
        self.assertEqual(opening_server(rows[:1], 0), 1)
        for bad in [rows[1:], rows[:2] + rows[1:], rows + raw([1], 5)]:
            self.assertIsNone(decode_game(bad, 0)[0])

    def test_historical_tiebreak_rules(self):
        self.assertFalse(is_tiebreak("wimbledon", 2018, "men", 5, 13))
        self.assertTrue(is_tiebreak("wimbledon", 2019, "men", 5, 25))
        self.assertFalse(is_tiebreak("frenchopen", 2021, "women", 3, 13))
        self.assertTrue(is_tiebreak("ausopen", 2020, "men", 5, 13))
        self.assertTrue(is_tiebreak("usopen", 2024, "women", 1, 13))
        self.assertTrue(is_tiebreak("wimbledon", 2022, "women", 3, 13))

    def test_raw_reader_keeps_unlabelled_opener_and_quarantines_reversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mid = "2024-usopen-1101"
            meta = root / "2024-usopen-matches.csv"
            meta.write_text(
                "match_id,match_num,player1,player2\n" + mid + ",1101,Alice,Beth\n"
            )
            infile = root / "2024-usopen-points.csv"
            with infile.open("w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "match_id",
                        "SetNo",
                        "GameNo",
                        "PointNumber",
                        "PointWinner",
                        "PointServer",
                        "GameWinner",
                    ],
                )
                writer.writeheader()
                for g, seq in [
                    (1, raw([1] * 4)),
                    (2, raw([2, 2], 5, 2)),
                    (1, raw([1], 7)),
                ]:
                    for r in seq:
                        writer.writerow(dict(match_id=mid, SetNo=1, GameNo=g, **r))
            games, audit, _ = read_games(root)
            self.assertEqual(games.game_no.tolist(), [1, 2])
            self.assertTrue(np.isnan(games.held.iloc[-1]))
            self.assertEqual(audit.nonchronological_suffix.iloc[0], 1)


class LeakageTests(unittest.TestCase):
    def test_current_result_and_suffix_cannot_move_current_or_prior_forecasts(self):
        data = game_history()
        mid = "2014-usopen-1100"
        first = predict_fold(season_features(data), 2014)
        changed = data.copy()
        condition = (changed.match_id == mid) & (changed.game_no >= 5)
        changed.loc[condition, "held"] = 1 - changed.loc[condition, "held"]
        changed.loc[condition, "serve_points_won"] = (
            5 - changed.loc[condition, "serve_points_won"]
        )
        second = predict_fold(season_features(changed), 2014)
        before = (first.match_id == mid) & (first.game_no <= 5)
        pd.testing.assert_frame_equal(
            first.loc[before, [*LIVE, "live"]], second.loc[before, [*LIVE, "live"]]
        )
        later = (first.match_id == mid) & (first.game_no == 7)
        self.assertNotEqual(
            first.loc[later, "live_point_delta"].item(),
            second.loc[later, "live_point_delta"].item(),
        )
        elsewhere = first.match_id != mid
        pd.testing.assert_series_equal(
            first.loc[elsewhere, "live"], second.loc[elsewhere, "live"]
        )

    def test_appending_future_season_preserves_fit_and_predictions(self):
        data = game_history()
        short = predict_fold(season_features(data[data.year <= 2013]), 2013)
        long = predict_fold(season_features(data.sample(frac=1, random_state=17)), 2013)
        pd.testing.assert_frame_equal(
            short.reset_index(drop=True), long.reset_index(drop=True)
        )

    def test_cold_start_and_opening_game(self):
        data = game_history()
        data.loc[data.year == 2014, "server"] = "unseen"
        f = season_features(data)
        new = f[f.year == 2014]
        np.testing.assert_allclose(new.server_rate, new.prior_hold)
        self.assertTrue(new.loc[new.game_no == 1, "live_point_delta"].eq(0).all())


class MarketTests(unittest.TestCase):
    def setUp(self):
        self.t = pd.Timestamp("2024-08-28T13:00:00Z")
        self.key = {
            "match_id": "2024-usopen-1101",
            "set_no": 1,
            "game_no": 1,
            "server": "alice",
            "receiver": "beth",
        }
        self.f = pd.DataFrame([dict(**self.key, year=2024, live=0.80, held=1)])
        self.m = pd.DataFrame(
            [
                dict(
                    **self.key,
                    market_id="m1",
                    market_type="GAME_WINNER",
                    settlement="HOLD",
                    ready_at=self.t,
                    decision_at=self.t,
                    first_serve_at=self.t + pd.Timedelta(seconds=8),
                )
            ]
        )
        self.q = pd.DataFrame([self.quote(0, 1.4), self.quote(5, 1.4)])

    def quote(self, secs, price):
        return {
            "market_id": "m1",
            "status": "OPEN",
            "received_at": self.t + pd.Timedelta(seconds=secs),
            "back_hold": price,
            "back_break": 3.4,
            "hold_size": 10.0,
        }

    def test_commission_and_net_returns(self):
        ledger, summary = replay(self.f, self.m, self.q)
        self.assertEqual(ledger.order_status.item(), "filled")
        self.assertAlmostEqual(summary["net_roi"], 0.4 * 0.98)
        self.assertEqual(summary["paired_market_games"], 1)
        self.assertAlmostEqual(ledger.market_p.item(), (1 / 1.4) / (1 / 1.4 + 1 / 3.4))
        self.f["held"] = 0
        self.m["settlement"] = "BREAK"
        self.assertEqual(replay(self.f, self.m, self.q)[1]["net_pnl_units"], -1)

    def test_post_decision_price_cannot_create_signal(self):
        self.q.loc[0, "back_hold"] = 1.10
        self.q.loc[1, "back_hold"] = 2.0
        self.assertEqual(
            replay(self.f, self.m, self.q)[0].order_status.item(), "below_threshold"
        )

    def test_limit_depth_suspension_staleness_and_latency(self):
        for column, value, status in [
            ("back_hold", 1.38, "limit_or_size_failed"),
            ("hold_size", 0.1, "limit_or_size_failed"),
            ("status", "SUSPENDED", "suspension_during_delay"),
        ]:
            with self.subTest(column=column):
                q = self.q.copy()
                q.loc[1, column] = value
                self.assertEqual(
                    replay(self.f, self.m, q)[0].order_status.item(), status
                )
        self.assertEqual(
            replay(self.f, self.m, self.q.iloc[:1])[0].order_status.item(),
            "no_live_fill",
        )
        self.m["first_serve_at"] = self.t + pd.Timedelta(seconds=5)
        self.assertEqual(
            replay(self.f, self.m, self.q)[0].order_status.item(), "too_late"
        )

    def test_void_unknown_label_and_unsettled(self):
        self.f["held"] = np.nan
        self.m["settlement"] = "VOID"
        ledger, res = replay(self.f, self.m, self.q)
        self.assertEqual(ledger.order_status.item(), "filled")
        self.assertIsNone(res["net_roi"])
        self.assertEqual(res["voids"], 1)
        self.m["settlement"] = "UNSETTLED"
        self.assertIsNone(replay(self.f, self.m, self.q)[1]["net_pnl_units"])

    def test_duplicate_market_quote_runner_and_clock_rejected(self):
        for m, q in [
            (pd.concat([self.m, self.m]), self.q),
            (self.m, pd.concat([self.q, self.q])),
            (self.m.assign(server="beth"), self.q),
            (self.m.assign(market_type="MATCH_WINNER"), self.q),
            (self.m.assign(ready_at="2024-08-28 13:00:00"), self.q),
            (self.m.assign(settlement="BREAK"), self.q),
        ]:
            with self.assertRaises(ValueError):
                replay(self.f, m, q)

    def test_missing_forecast_is_visible(self):
        ledger, res = replay(self.f.iloc[0:0], self.m, self.q)
        self.assertEqual(ledger.order_status.item(), "no_eligible_forecast")
        self.assertEqual(res["mapped_eligible_games"], 0)

    def test_reopened_book_after_suspension_cancels_pending_order(self):
        halted = self.quote(2, 1.4)
        halted["status"] = "SUSPENDED"
        book = pd.concat([self.q, pd.DataFrame([halted])])
        self.assertEqual(
            replay(self.f, self.m, book)[0].order_status.item(),
            "suspension_during_delay",
        )

    def test_quote_after_arrival_does_not_improve_fill(self):
        q = self.q.copy()
        q.loc[1, "back_hold"] = 1.35
        q = pd.concat([q, pd.DataFrame([self.quote(6, 1.8)])])
        self.assertEqual(
            replay(self.f, self.m, q)[0].order_status.item(), "limit_or_size_failed"
        )


class RealDataTests(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("TENNIS_PBP_DIR"),
        "Set TENNIS_PBP_DIR for empirical prefix replay",
    )
    def test_real_match_prefix_reproduces_archived_live_prediction(self):
        games, _, _ = read_games(Path(os.environ["TENNIS_PBP_DIR"]))
        results = Path(os.environ.get("HOLD_RESULTS", "results"))
        saved = pd.read_csv(results / "forecasts.csv.gz")
        target = saved[
            (saved.year == 2024)
            & (saved.game_no == 5)
            & (saved.set_no == 2)
            & saved.held.notna()
        ].iloc[0]
        past = games[games.year < 2024]
        match = games[
            (games.match_id == target.match_id)
            & ((games.set_no < 2) | ((games.set_no == 2) & (games.game_no <= 5)))
        ].copy()
        # At the opening instant the final game has no result or completed points.
        match.loc[match.index[-1], ["held", "serve_points_won", "points"]] = [
            np.nan,
            0,
            0,
        ]
        replayed = predict_fold(
            season_features(pd.concat([past, match], ignore_index=True)), 2024
        ).iloc[-1]
        self.assertEqual(tuple(target[k] for k in KEY), tuple(replayed[k] for k in KEY))
        self.assertAlmostEqual(replayed.live, target.live, places=11)
        manifest = json.loads((results / "run.json").read_text())
        self.assertEqual(
            manifest["test_games"], int(saved.loc[saved.year >= 2022, "held"].count())
        )


if __name__ == "__main__":
    unittest.main()
