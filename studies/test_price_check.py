import unittest

import numpy as np
import pandas as pd
from price_check import full_keys, price_thresholds, short_key


class PriceCheckTests(unittest.TestCase):
    def test_mapping_names_without_results(self):
        self.assertIn(short_key("De Minaur A."), full_keys("Alex de Minaur"))
        self.assertIn(short_key("Nadal R."), full_keys("Rafael Nadal"))
        self.assertIn(short_key("Swiatek I."), full_keys("Iga Świątek"))

    def test_back_and_lay_limits_deliver_net_hurdle(self):
        p = np.array([0.12, 0.53, 0.88])
        t = price_thresholds(
            pd.DataFrame(
                {
                    "year": 2023,
                    "match_id": ["x", "y", "z"],
                    "set_no": 1,
                    "game_no": 2,
                    "breaker": "a",
                    "break_type": "middle",
                    "p_match_base": p,
                    "p_match_path": p,
                }
            )
        )
        for model in ["base", "path"]:
            net_back = p * (t["min_back_" + model] - 1) * 0.98 - (1 - p)
            net_lay = (1 - p) * 0.98 / (t["max_lay_" + model] - 1) - p
            np.testing.assert_allclose(net_back, 0.02)
            np.testing.assert_allclose(net_lay, 0.02)
        self.assertTrue(t.move_pp.eq(0).all())
