"""Unit and causal regression tests for the post-break replay."""

import csv
import os
import tempfile
import unittest
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import postbreak as pb


def match_points(sets):
    """A deterministic synthetic scoring feed. Each game ends to love."""
    points = []
    point = 0
    server = 1
    for sn, winners in enumerate(sets, 1):
        for gn, winner in enumerate(winners, 1):
            for k in range(4):
                point += 1
                points.append(
                    {
                        "SetNo": str(sn),
                        "GameNo": str(gn),
                        "PointNumber": str(point),
                        "PointWinner": str(winner),
                        "PointServer": str(server),
                        "GameWinner": str(winner) if k == 3 else "0",
                        "SetWinner": "0",
                        "ElapsedTime": f"0:{point:02d}:00",
                    }
                )
            server = 3 - server
    return points


META = {
    "match_id": "2024-usopen-2101",
    "match_num": "2101",
    "player1": "Player Alpha",
    "player2": "Player Beta",
}


def scan(rows, meta=META):
    return pb.scan_match(rows, meta, 2024, "usopen", Counter())


class ReplayTests(unittest.TestCase):
    def test_prefix_keeps_event_when_future_outcomes_missing(self):
        rows = match_points([[2] * 6, [2] * 6])
        full = scan(rows)
        prefix = scan(rows[:4])
        self.assertEqual(len(prefix), 1)
        self.assertTrue(
            np.isnan(prefix[0]["y_match"]) and np.isnan(prefix[0]["y_hold"])
        )
        skip = {"y_match", "y_hold"}
        self.assertEqual(
            {k: v for k, v in full[0].items() if k not in skip},
            {k: v for k, v in prefix[0].items() if k not in skip},
        )
        self.assertEqual(full[0]["breaker"], "player beta")
        self.assertEqual(full[0]["y_match"], 1)
        self.assertEqual(full[0]["y_hold"], 1)

    def test_suffix_mutation_changes_labels_only_and_preserves_oriented_strength_inputs(
        self,
    ):
        common = match_points([[2]])[:4]
        continued = match_points([[2, 1, 1, 1, 1, 1, 1], [1] * 6])
        first = scan(common)[0]
        full = scan(continued)[0]
        self.assertEqual(full["y_hold"], 0)
        self.assertEqual(full["y_match"], 0)
        for k in set(first) - {"y_hold", "y_match"}:
            self.assertEqual(full[k], first[k])

    def test_match_clinching_break_excluded_and_no_final_winner_orientation_feature(
        self,
    ):
        # Player one wins in straight sets, breaking in game 12.
        rows = match_points([[1] * 6, [1] * 6])
        events = scan(rows)
        self.assertFalse(any(e["set_no"] == 2 and e["game_no"] == 6 for e in events))
        with_conflict = scan(rows, dict(META, winner="2"))
        self.assertTrue(all(np.isnan(e["y_match"]) for e in with_conflict))
        self.assertEqual(len(with_conflict), len(events))
        for a, b in zip(events, with_conflict):
            for k in set(a) - {"y_match", "y_hold"}:
                self.assertEqual(a[k], b[k])

    def test_tiebreak_next_forecast_has_no_regular_hold_label(self):
        # At 5-6 player 2 returns in game 12 (player 1 began receiving).
        winners = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 2, 1]
        event = scan(match_points([winners]))[-1]
        self.assertEqual(event["game_no"], 12)
        self.assertEqual((event["games_b"], event["games_o"]), (6, 6))
        self.assertEqual(event["regular_next"], 0)
        self.assertTrue(np.isnan(event["y_hold"]))

    def test_snapshot_rules_for_set_end_and_odd_game_changeovers(self):
        events = scan(match_points([[1, 1, 2, 1, 1, 1, 1], [1] * 6]))
        e = next(e for e in events if e["set_no"] == 1 and e["game_no"] == 3)
        self.assertEqual(e["changeover"], 1)
        end = scan(match_points([[1] * 6, [1] * 6]))
        e = next(e for e in end if e["set_no"] == 1 and e["game_no"] == 6)
        self.assertEqual((e["end_set"], e["next_set_no"], e["next_game_no"]), (1, 2, 1))

    def test_break_path_deuce_vs_love(self):
        point = match_points([[2]])[0]
        rows = [
            dict(
                point,
                PointNumber=str(i),
                PointWinner=str(w),
                GameWinner="2" if i == 8 else "0",
            )
            for i, w in enumerate([1, 2, 1, 2, 1, 2, 2, 2], 1)
        ]
        self.assertEqual(scan(rows)[0]["break_type"], "deuce")
        self.assertEqual(scan(match_points([[2]]))[0]["break_type"], "love")


class ScoreModelTests(unittest.TestCase):
    def test_level_match_with_identical_players_is_even(self):
        for tour, slam, year in [
            ("women", "frenchopen", 2015),
            ("men", "usopen", 2024),
        ]:
            data = pd.DataFrame(
                [
                    {
                        "tour": tour,
                        "slam": slam,
                        "year": year,
                        "sets_b": 0,
                        "sets_o": 0,
                        "games_b": 0,
                        "games_o": 0,
                        "h_breaker": 0.75,
                        "h_broken": 0.75,
                    }
                ]
            )
            self.assertAlmostEqual(pb.mechanical(data).iat[0], 0.5, places=10)

    def test_against_game_by_game_recursion_with_advantage_at_six_all(self):
        h, other = 0.8, 0.7
        adv = h * (1 - other) / (h * (1 - other) + (1 - h) * other)

        @lru_cache(None)
        def reference(a, b, first):
            if max(a, b) >= 6 and abs(a - b) >= 2:
                return float(a > b)
            if a == b and a >= 5:
                return adv
            p = h if first else 1 - other
            return p * reference(a + 1, b, not first) + (1 - p) * reference(
                a, b + 1, not first
            )

        for a, b in [(0, 0), (1, 4), (5, 2), (6, 5), (5, 6), (8, 8)]:
            got = pb.set_equity(np.array([h]), np.array([other]), a, b, 0, 0)[0]
            self.assertAlmostEqual(got, reference(a, b, True), places=11)

    def test_player_equity_increases_with_score_advantage(self):
        states = [
            {
                "tour": "men",
                "slam": "wimbledon",
                "year": 2024,
                "sets_b": 1,
                "sets_o": 1,
                "games_b": k,
                "games_o": 2,
                "h_breaker": 0.79,
                "h_broken": 0.76,
            }
            for k in [1, 2, 3]
        ]
        self.assertTrue(np.all(np.diff(pb.mechanical(pd.DataFrame(states))) > 0))

    def test_hold_to_point_inversion(self):
        for p in [0.4, 0.5, 0.62, 0.7]:
            self.assertAlmostEqual(
                np.interp(pb.advantage_game(p), pb.HOLD_GRID, pb.POINT_GRID),
                p,
                places=7,
            )


class FittingTests(unittest.TestCase):
    def test_current_year_labels_and_future_year_features_do_not_change_predictions(
        self,
    ):
        rows = []
        for year in [2017, 2018, 2019, 2020]:
            for i in range(25):
                row = {
                    k: float(((i + 1) * (j + 1)) % 13)
                    for j, k in enumerate(pb.BASE + pb.PATH)
                }
                row.update(
                    year=year,
                    y_hold=int(i % 3 != 0),
                    y_match=int(i % 5 != 0),
                    regular_next=int(i % 7 != 0),
                )
                rows.append(row)
        data = pd.DataFrame(rows)
        first = pb.annual_fit(data, years=[2019])
        data.loc[data.year == 2019, ["y_hold", "y_match"]] = 0
        data.loc[data.year == 2020, pb.BASE + pb.PATH] = 0
        second = pb.annual_fit(data, years=[2019])
        for k in ["p_match_base", "p_match_path", "p_hold_base", "p_hold_path"]:
            np.testing.assert_allclose(first[k], second[k], equal_nan=True)


class EmpiricalPrefixTests(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("TENNIS_PBP_DIR"), "Set TENNIS_PBP_DIR for raw archived replay"
    )
    def test_truncating_raw_match_reproduces_all_four_archived_forecasts(self):
        source = Path(os.environ["TENNIS_PBP_DIR"])
        root = Path(__file__).resolve().parent
        forecasts = pd.read_csv(root / "results/postbreak/forecasts.csv.gz")
        mid = "2024-usopen-1101"
        anchor = forecasts[
            (forecasts.match_id == mid)
            & (forecasts.set_no == 1)
            & (forecasts.game_no == 4)
        ].iloc[0]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for path in source.glob("????-*-points.csv"):
                if int(path.name[:4]) < 2024:
                    for f in [
                        path,
                        path.with_name(path.name.replace("points", "matches")),
                    ]:
                        (work / f.name).symlink_to(f)
            for category in ["matches", "points"]:
                name = f"2024-usopen-{category}.csv"
                with (
                    (source / name).open(encoding="utf-8-sig", newline="") as old,
                    (work / name).open("w", newline="") as new,
                ):
                    reader = csv.DictReader(old)
                    writer = csv.DictWriter(new, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    for row in reader:
                        if row["match_id"] != mid:
                            continue
                        if category == "matches":
                            row["winner"] = ""
                            row["status"] = ""
                        writer.writerow(row)
                        if category == "matches" or row["PointNumber"] == str(
                            anchor.terminal_point_number
                        ):
                            break
            games, _, _ = pb.original.read_games(work)
            events, _ = pb.extract(work)
            features = pb.add_design(pb.hold_strengths(games, events))
            prefix = pb.annual_fit(features, years=[2024]).iloc[-1]
            self.assertEqual(
                (prefix.match_id, prefix.set_no, prefix.game_no), (mid, 1, 4)
            )
            self.assertTrue(pd.isna(prefix.y_hold) and pd.isna(prefix.y_match))
            for col in [
                "h_breaker",
                "h_broken",
                "mechanical",
                "p_hold_base",
                "p_hold_path",
                "p_match_base",
                "p_match_path",
            ]:
                self.assertAlmostEqual(prefix[col], anchor[col], places=10, msg=col)


if __name__ == "__main__":
    unittest.main()
