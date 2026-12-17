"""Regression tests for no-lookahead and carrying a recorded quote across player orientations."""

import unittest

import numpy as np
import pandas as pd
from carryover import (
    MOM,
    estimate,
    game_margin,
    make_features,
    odds_prob,
    trade_scenario,
)
from pandas.testing import assert_frame_equal


def small_history():
    rows = []
    for n in range(12):
        players = [("x", "z"), ("y", "w")] if n % 2 == 0 else [("x", "y"), ("z", "w")]
        for j, (w, l) in enumerate(players):
            if (n + j) % 3 == 0:
                w, l = l, w
            rows.append(
                {
                    "match_id": f"m{2 * n + j}",
                    "date": pd.Timestamp("2019-03-01") + pd.Timedelta(days=n),
                    "tour": "ATP",
                    "surface": "Hard",
                    "w": w,
                    "l": l,
                    "p_w": 0.65,
                    "pc_w": 0.60,
                    "odds_w": 1.5,
                    "odds_l": 2.7,
                    "score": "6-3 6-4",
                    "complete": True,
                    "best_of": 3,
                }
            )
    return pd.DataFrame(rows)


class CarryoverTests(unittest.TestCase):
    def test_margin_and_two_sided_market(self):
        self.assertAlmostEqual(game_margin("7-6(5) 6-2", True), 5 / 21)
        self.assertTrue(np.isnan(game_margin("4-1 4-2", True)))
        self.assertTrue(np.isnan(game_margin("7-6(5) 2-2 RET", False)))
        self.assertAlmostEqual(odds_prob(2.0, 1.9), 1.9 / 3.9)
        self.assertTrue(np.isnan(odds_prob(2.0, np.nan)))

    def test_current_result_hidden_until_after_decision(self):
        source = small_history()
        anchor = source.iloc[12]
        first = make_features("example", source)
        altered = source.copy()
        ix = altered.match_id.eq(anchor.match_id)
        for a, b in [("w", "l"), ("odds_w", "odds_l")]:
            altered.loc[ix, [a, b]] = altered.loc[ix, [b, a]].to_numpy()
        for c in ["p_w", "pc_w"]:
            altered.loc[ix, c] = 1 - altered.loc[ix, c]
        altered.loc[ix, "score"] = "6-0 6-0"
        second = make_features("example", altered)
        fields = ["date", "player_a", "player_b", "odds_a", "odds_b", *MOM]
        assert_frame_equal(
            first.loc[first.match_id.eq(anchor.match_id), fields],
            second.loc[second.match_id.eq(anchor.match_id), fields],
        )
        self.assertNotEqual(
            first.loc[first.match_id.eq(anchor.match_id), "y"].item(),
            second.loc[second.match_id.eq(anchor.match_id), "y"].item(),
        )

    def test_adding_future_matches_is_invariant(self):
        history = small_history()
        short = history[history.date < history.date.max() - pd.Timedelta(days=2)]
        earlier = make_features("example", short)
        all_games = make_features("example", history.sample(frac=1, random_state=31))
        assert_frame_equal(
            earlier,
            all_games[all_games.match_id.isin(earlier.match_id)].reset_index(drop=True),
        )
        market = earlier.dropna(subset=MOM)
        p, _ = estimate(market, market, MOM)
        swapped = market.copy()
        swapped[MOM] = -market[MOM]
        other, _ = estimate(market, swapped, MOM)
        np.testing.assert_allclose(p, 1 - other)

    def test_same_day_ambiguity_blocks_next_history(self):
        history = small_history()
        history.loc[history.match_id.eq("m12"), "date"] = history.loc[
            history.match_id.eq("m10"), "date"
        ].item()
        f = make_features("example", history)
        x = f[f.player_a.eq("x") | f.player_b.eq("x")]
        next_ = x[x.date > history.loc[history.match_id.eq("m12"), "date"].item()].iloc[
            0
        ]
        self.assertFalse(next_.history_ok)

    def test_retirement_and_missing_score_clear_prior_surprise(self):
        history = small_history()
        history.loc[history.match_id.eq("m12"), "complete"] = False
        f = make_features("example", history)
        row = f[f.match_id.eq("m12")].iloc[0]
        self.assertTrue(np.isnan(row.y))
        next_ = f[
            (f.date > row.date)
            & ((f.player_a == row.player_a) | (f.player_b == row.player_a))
        ].iloc[0]
        self.assertFalse(next_.history_ok)

    def test_all_orders_include_unknown_settlements(self):
        d = pd.DataFrame(
            {
                "source": ["TennisData_B365"] * 3,
                "p_momentum": [0.75, 0.75, 0.15],
                "p_base": [0.70, 0.70, 0.22],
                "odds_a": [1.5, 1.5, 8.0],
                "odds_b": [2.8, 2.8, 1.3],
                "y": [1, np.nan, 0],
                "date": pd.to_datetime(["2020-08-20"] * 3),
            }
        )
        trades, summary = trade_scenario(d)
        self.assertEqual(trades.side.tolist(), ["A", "A", "B"])
        self.assertEqual(summary.iloc[0].unverified_settlements, 1)
        self.assertAlmostEqual(summary.iloc[0].known_profit_units, 0.8)
        self.assertAlmostEqual(summary.iloc[0].net_if_all_unknown_lose, -0.2)


if __name__ == "__main__":
    unittest.main()
