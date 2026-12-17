# Pricing a tennis set

Hold probabilities alone determine the chance of each score up to 6–6 if successive games are independent and service alternates. At 6–6 the example uses a separate 50% tiebreak assumption.

```sh
python -m pip install numpy pytest
python run.py
python -m pytest tests -q
```

With A serving first and hold probabilities of 0.79 and 0.64, the exact probability of 6–2 is **10.19%**. A sample of 20,000 paths at seed 42 gives **9.95%**. The simulation is a check on the recursion. Changing the seed changes only the sample.

[Point to game](tennis_sim/markov.py) · [Game to set](tennis_sim/set_filter.py) · [Independent sampler](tennis_sim/simulate.py) · [Tests](tests/test_set_termination.py)

The example covers one set with fixed parameters. Estimating how those parameters change during play is a separate [forecasting problem](../studies/README.md).
