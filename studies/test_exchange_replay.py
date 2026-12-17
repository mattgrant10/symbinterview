"""Deterministic microstructure tests. All fixtures are artificial and excluded from performance."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from exchange_replay import load_inputs, replay, summarise
from exchange_sensitivity import scenario_clocks


class ReplayChecks(unittest.TestCase):
    def setUp(self):
        self.t = pd.Timestamp("2024-09-05T15:00:00Z")
        self.k = {"match_id": "2024-usopen-1711", "set_no": 1, "game_no": 1}
        self.f = pd.DataFrame(
            [
                {
                    **self.k,
                    "year": 2024,
                    "breaker": "a",
                    "broken": "b",
                    "break_type": "love",
                    "p_match_base": 0.50,
                    "p_match_path": 0.75,
                    "y_match": 1,
                }
            ]
        )
        self.c = pd.DataFrame(
            [
                {
                    **self.k,
                    "breaker": "a",
                    "broken": "b",
                    "market_type": "MATCH_ODDS",
                    "market_id": "m1",
                    "breaker_id": "r1",
                    "broken_id": "r2",
                    "confirmed_at": self.t,
                    "next_point_start_at": self.t + pd.Timedelta(seconds=12),
                }
            ]
        )
        self.s = pd.DataFrame(
            [{"market_id": "m1", "settlement": "SETTLED", "winner_runner_id": "r1"}]
        )
        self.b = pd.DataFrame(self.quotes(1) + self.quotes(4.8))

    def quotes(
        self, seconds, back=2, lay=2.04, status="OPEN", size=20, delay=3, receipt=0.5
    ):
        time = self.t + pd.Timedelta(seconds=seconds)
        shared = {
            "market_id": "m1",
            "published_at": time,
            "received_at": time + pd.Timedelta(seconds=receipt),
            "status": status,
            "in_play": True,
            "back_size": size,
            "lay_size": size,
            "bet_delay_s": delay,
        }
        return [
            {**shared, "runner_id": rid, "back_odds": bk, "lay_odds": ly}
            for rid, bk, ly in [("r1", back, lay), ("r2", 1.98, 2.02)]
        ]

    def run_case(self):
        return replay(self.f, self.c, self.b, self.s)

    def path(self):
        return self.run_case()[1].query("policy == 'path'").iloc[0]

    def test_backward_asof_at_venue_and_commission(self):
        # Signal revealed at t+1.5, venue arrival t+5; fill's publication at +4.8
        # is visible to the matching engine even though subscriber receives it only at +5.3.
        o, trades = self.run_case()
        r = trades.query("policy=='path'").iloc[0]
        self.assertEqual(r.order_status, "filled")
        self.assertEqual(r.arrival_at, self.t + pd.Timedelta(seconds=5))
        self.assertAlmostEqual(r.net_pnl, 0.98)
        self.assertEqual(
            trades.query("policy=='baseline'").order_status.item(), "below_threshold"
        )
        summary = summarise(o, trades)
        self.assertAlmostEqual(summary["policies"]["path"]["return_on_liability"], 0.98)
        self.assertEqual(summary["matched_comparison_games"], 1)

    def test_one_fill_per_market_per_policy(self):
        self.f = pd.concat([self.f, self.f.assign(game_no=3)])
        c = self.c.copy()
        c["game_no"] = 3
        c["confirmed_at"] += pd.Timedelta(seconds=20)
        c["next_point_start_at"] += pd.Timedelta(seconds=20)
        self.c = pd.concat([self.c, c])
        self.b = pd.concat([self.b, pd.DataFrame(self.quotes(21) + self.quotes(24.8))])
        trades = self.run_case()[1]
        self.assertEqual(
            trades.query("policy=='path'").order_status.tolist(),
            ["filled", "already_exposed"],
        )

    def test_future_price_cannot_generate_signal_or_fill(self):
        self.f["p_match_path"] = 0.50
        self.b = pd.DataFrame(
            self.quotes(1)
            + self.quotes(4.8, back=3, lay=3.1)
            + self.quotes(5.1, back=4, lay=4.2)
        )
        self.assertEqual(self.path().order_status, "below_threshold")
        self.f["p_match_path"] = 0.75
        self.b = pd.DataFrame(
            self.quotes(1)
            + self.quotes(4.8, back=1.3, lay=1.4)
            + self.quotes(5.1, back=3, lay=3.1)
        )
        self.assertEqual(self.path().order_status, "limit_or_depth_failed")

    def test_crossing_stale_suspension_and_next_point(self):
        self.c["next_point_start_at"] = self.t + pd.Timedelta(seconds=5)
        self.assertEqual(self.path().order_status, "too_late")
        self.c["next_point_start_at"] = self.t + pd.Timedelta(seconds=12)
        for b, status in [
            (self.quotes(1), "stale_or_closed_at_arrival"),
            (
                self.quotes(1) + self.quotes(2, status="SUSPENDED") + self.quotes(4.8),
                "state_changed_in_delay",
            ),
            (
                self.quotes(1) + self.quotes(4.8, back=2.8, lay=2.3),
                "state_changed_in_delay",
            ),
            (self.quotes(1) + self.quotes(4.8, size=0.01), "limit_or_depth_failed"),
        ]:
            with self.subTest(status=status):
                self.b = pd.DataFrame(b)
                self.assertEqual(self.path().order_status, status)

    def test_lay_liability_and_different_winner(self):
        self.f["p_match_path"] = 0.20
        self.f["y_match"] = 0
        self.s["winner_runner_id"] = "r2"
        r = self.path()
        self.assertEqual(r.side, "LAY")
        self.assertAlmostEqual(r.liability, 1)
        self.assertAlmostEqual(r.net_pnl, 0.98 / 1.04)
        self.f["y_match"] = 1
        self.s["winner_runner_id"] = "r1"
        self.assertAlmostEqual(self.path().net_pnl, -1)

    def test_unsettled_and_void_do_not_filter_signals(self):
        for state in ["VOID", "UNSETTLED"]:
            self.s["settlement"] = state
            self.s["winner_runner_id"] = None
            opp, orders = self.run_case()
            self.assertEqual(
                orders.query("policy=='path'").order_status.item(), "filled"
            )
            result = summarise(opp, orders)["policies"]["path"]
            self.assertIsNone(result["return_on_liability"])
            self.assertEqual(result["net_pnl"], 0.0 if state == "VOID" else None)

    def test_ambiguous_clocks_and_runner_orientation_rejected(self):
        for c in [
            self.c.assign(breaker="b"),
            self.c.assign(next_point_start_at=self.t),
            self.c.assign(confirmed_at="2024-09-05T15:00:00"),
            self.c.assign(breaker_id="unknown"),
            self.c.assign(market_type="GAME_WINNER"),
            pd.concat([self.c, self.c]),
        ]:
            with self.assertRaises(ValueError):
                replay(self.f, c, self.b, self.s)

    def test_clock_absence_coverage_and_no_claimed_return(self):
        self.c["next_point_start_at"] = pd.NaT
        opp, orders = self.run_case()
        self.assertEqual(opp.quote_status.item(), "unverified_event_clock")
        self.assertTrue(orders.empty)
        self.c = self.c.iloc[0:0]
        self.assertEqual(self.run_case()[0].quote_status.item(), "no_mapping")
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            p = folder / "forecasts.csv"
            self.f.to_csv(p, index=False)
            _, _, summary = load_inputs(
                p, folder / "clock", folder / "book", folder / "settlement"
            )
            self.assertIsNone(summary["net_pnl"])

    def test_scope_and_timezone(self):
        self.f["year"] = 2021
        self.c[["confirmed_at", "next_point_start_at"]] = self.c[
            ["confirmed_at", "next_point_start_at"]
        ].apply(lambda s: s - pd.DateOffset(years=3))
        self.b[["published_at", "received_at"]] = self.b[
            ["published_at", "received_at"]
        ].apply(lambda s: s - pd.DateOffset(years=3))
        self.assertTrue(self.run_case()[0].empty)
        self.assertEqual(
            replay(self.f, self.c, self.b, self.s, sample="development")[
                0
            ].quote_status.item(),
            "eligible",
        )

    def test_quote_published_before_break_delivered_after_confirmation(self):
        arrival_lagged = pd.DataFrame(self.quotes(-1, receipt=2))
        b = pd.concat([arrival_lagged, self.b])
        opp, _ = replay(self.f, self.c, b, self.s)
        self.assertEqual(opp.signal_at.item(), self.t + pd.Timedelta(seconds=1.5))

    def test_scenario_start_and_end_semantics(self):
        self.f["terminal_point_number"] = 9
        audit = self.c[[*self.k, "market_id", "breaker"]].copy()
        audit = audit.assign(
            terminal_point_number=9,
            terminal_point_vendor_elapsed="0:05:20",
            next_point_vendor_elapsed="0:06:00",
        )
        clocks = scenario_clocks(
            audit, self.f, self.t, "end", 0, 12, {"a": "r1", "b": "r2"}
        )
        self.assertEqual(
            clocks.confirmed_at.item(), self.t + pd.Timedelta(seconds=320.5)
        )
        self.assertEqual(
            clocks.next_point_start_at.item(), self.t + pd.Timedelta(seconds=348)
        )
        clocks = scenario_clocks(
            audit, self.f, self.t, "start", 0, 12, {"a": "r1", "b": "r2"}
        )
        self.assertEqual(
            clocks.confirmed_at.item(), self.t + pd.Timedelta(seconds=332.5)
        )
        self.assertEqual(
            clocks.next_point_start_at.item(), self.t + pd.Timedelta(seconds=360)
        )


if __name__ == "__main__":
    unittest.main()
