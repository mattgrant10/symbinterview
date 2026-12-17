# Tennis forecasting | Matthew Grant

[Pre-match player strength](prematch/README.md) · [Set pricing](pricing/README.md) · [In-play studies](studies/README.md) · [Execution tests](studies/test_exchange_replay.py)

## Does updating serve strength help?

How much should the first few service games change a forecast? The [hold study](studies/hold_backtest.py) compares two forecasts made just before the first point of each game. Updating the server and returner estimates from points already played improved log loss in each of three seasons. Once those updates were in place, knowing **how** the player broke serve added very little.

| Forecast | Scored events | Baseline log loss | With extra information |
|---|---:|---:|---:|
| [Hold, using points already played](studies/tables/hold.csv) | 43,027 | 0.537236 | 0.531751 |
| [Hold immediately after a break, adding break type](studies/tables/postbreak.csv) | 9,852 | 0.521864 | 0.521848 |
| [Match winner after a break, adding break type](studies/postbreak.py) | 9,599 | 0.464259 | 0.464307 |
| [Next match, adding previous performance surprise](studies/carryover.py) | 4,109 | 0.593272 | 0.593379 |

Lower log loss is better. Compare columns within a row. The first three rows cover Wimbledon and the US Open in 2022–24. The last uses ATP and WTA opening prices in 2026.

**[Methods, data sources and reproduction](studies/README.md)** · [Execution simulation](studies/exchange_replay.py) · [Timing scenarios](studies/tables/timing.csv) · [Commit history](https://github.com/mattgrant10/symbinterview/commits/refactor/cli-readme/)

## Two ways to use game scores

- **[Estimate player strength](prematch/README.md).** In the historical ATP comparison, game share improved on binary results but lagged market prices. A revised eligibility test addresses the risk of selecting players using future appearances.
- **[Price a set](pricing/README.md).** A player holds 79% of service games and the opponent holds 64%. With the stronger server starting, the exact probability of a 6–2 set is 10.19%. Compare that calculation with 20,000 simulated paths.

## Can the forecasts be traded?

The only order book covers the 2021 US Open men's final. It gives 14,735 updates to test reconstruction, latency and partial fills. None of the 9,939 subsequent evaluation decisions has a verified executable quote. [Return on liability is therefore unavailable](studies/tables/execution.json). A sensitivity check varies clock alignment and commission for that single final.

## Run the checks

From the repository root with Python 3.11 or 3.12 in an isolated environment

```sh
python -m pip install -r requirements-test.txt
python -m pytest -q
```

The offline tests cover scoring rules, time cutoffs, price limits and order handling. Two additional tests compare forecasts before and after truncating a real match, once local inputs have been prepared.

## Earlier work

The original [symbolic regression comparison](tennis_ml_comparison.py) and [notebook](symbolic_vs_deep_notebook.ipynb) are exploratory. The rank-based target can be inferred from winner and loser columns, and the script uses a random split. Its scores cannot measure pre-match forecasting skill. The chronological studies above run independently.

Other projects on this account include [NBA player distributions](https://github.com/mattgrant10/nba_backtest) and [probability simulations](https://github.com/mattgrant10/prob-lab).
