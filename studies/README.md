# What changes after a break of serve?

A player held serve after 77.83% of breaks to love and 76.01% of breaks that reached deuce. The raw difference could reflect who was playing. The adjusted contrast in hold residuals was **+1.87 percentage points**, with a match-level 95% interval from **−0.81 to +4.54**. The [paired loss intervals](tables/postbreak_intervals.csv) also include zero for both outcomes. I kept the simpler specification.

## Forecast cutoffs

1. **Before the first point.** [hold_backtest.py](hold_backtest.py) reconstructs ordinary service games and updates historical player estimates using only prior points. Of 43,092 test forecasts, 65 had unresolved outcomes. The paired change over 43,027 scored games in 1,514 matches was −0.005484 in log loss ([95% interval](tables/hold_intervals.csv) −0.006644 to −0.004312, 4,000 resamples).
2. **After a confirmed break.** [postbreak.py](postbreak.py) observes the score and the points of the break before adding indicators for how it happened. Of 9,939 non-terminal breaks, 61 preceded a tiebreak and 26 lacked a resolved next-game label. The match outcome was unavailable in 340 cases. Intervals resample whole matches 3,000 times.
3. **Before the next match.** [carryover.py](carryover.py) tests whether the previous game-share surprise improves on prices, ratings, surface and rest. The [earlier replication](tables/carryover.csv) also deteriorated slightly, from 0.594024 to 0.594057 over 11,710 matches. Opening prices and closing prices answer different questions.

## Reproduction

Run the commands from this folder after installing [requirements.txt](requirements.txt). The [input hashes](tables/inputs.csv) identify the 49 editions used. Put the matching pairs of `YYYY-event-points.csv` and `YYYY-event-matches.csv` directly in a local directory.

```sh
export TENNIS_PBP_DIR=/absolute/path/to/points
python hold_backtest.py --data-dir "$TENNIS_PBP_DIR"
python postbreak.py --data-dir "$TENNIS_PBP_DIR"
python -m unittest discover -v
```

This writes local ledgers under `results/`. Compare the score tables with [hold](tables/hold.csv) and [post-break](tables/postbreak.csv). Tests that use the environment variable require both ledgers. Without that variable the synthetic tests run independently.

## Exchange clocks

[exchange_data.py](exchange_data.py) reconstructs the two runner ladders from a single [archived Betfair example](https://github.com/kito129/betfairHitoricalRawDataConversion/tree/dd9818409dfc24832a0032eb9f221415960a941a). With permission to use the source, run the following after the post-break step. The first command downloads the example and checks its hash.

```sh
python exchange_data.py --refresh
python exchange_replay.py
python exchange_sensitivity.py
```

The [clock audit](tables/clock_audit.csv) records why the next serve could not be timed reliably. A displayed news minute gives insufficient precision. The [60 scenarios](tables/timing.csv) vary assumptions about the same final. Both policies had identical simulated P&L within each paired scenario. Counting these as 60 independent matches would inflate the sample.

## Data and attribution

- Point archive by [Jeff Sackmann / Tennis Abstract](https://github.com/JeffSackmann/tennis_slam_pointbypoint), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The derived hold and post-break tables are distributed under that licence.
- Opening-price data by [Min Maxxxer / Tennis Odds Actor](https://huggingface.co/datasets/minmaxxxer/atp-wta-matches-with-odds), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and earlier prices from [Tennis-Data](https://www.tennis-data.co.uk/data.php). The [price manifest](tables/price_sources.json) lists the four source CSVs and the locally prepared legacy extract. To rerun this separate study use `python carryover.py --data-dir /path/to/carryover` with that layout. The prepared legacy extract is required.
- Raw point records, order books and price files are excluded from this study folder. The tables are aggregate research outputs. No live orders were placed.
