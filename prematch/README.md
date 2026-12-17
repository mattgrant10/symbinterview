# Pre-match player strength

In a paired comparison, the log odds of A beating B depend on the difference in their ratings. A match result supplies one binary outcome. A [game-share likelihood](tennis_quant/models/game_binomial.py) also distinguishes a narrow victory from a one-sided match. Games share service conditions, and the set stops according to its score. Treat the binomial likelihood as a working approximation.

## Original ATP comparison

| Specification | Log loss | Brier score |
|---|---:|---:|
| Match outcomes | 0.749 | 0.238 |
| Game share | 0.668 | 0.233 |
| Margin-adjusted market | 0.596 | 0.206 |

The original 2020–24 comparison used 16,904 forecasts. The 10.8% loss reduction is relative to the match model. The market performed better than both. Those numbers belong to a retrospective population with a ten-appearance filter applied across the full archive.

## Revised timing and tests

Run from this directory. The fixtures include reordered players, a new entrant, two matches on one date. No external ATP file is required.

```sh
python -m pip install numpy pandas scipy pytest
python -m pytest tests -q
```

[forecast_after_2020](tennis_quant/forecasting.py) accepts a prepared DataFrame. Pass `min_prior_matches=10` to evaluate only players with ten earlier matches. The model trains on earlier dates and eligibility is frozen at the start of each day. See the [test fixture](tests/test_forecasting.py). The original table has not been re-estimated under the revised rule.

[Preprocessing](tennis_quant/preprocess.py) assumes a winner-first source. The swap indicator is for auditing only. Including it as a feature would reveal the outcome. The [match conversion](tennis_quant/models/match_conversion.py) treats a set as first to six. The [separate pricing example](../pricing/README.md) instead tracks service order and a tiebreak at 6–6.

This directory includes the estimation and validation code. The original assignment materials, raw data and outputs containing individual records are excluded.
