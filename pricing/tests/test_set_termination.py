import pytest
from tennis_sim import SetModel
from tennis_sim.simulate import simulate_sets


def test_tiebreak_at_six_all():
    scores = SetModel().compute_set_distribution(1, 1, tiebreak_A=0.65)
    assert scores["7-6"] == pytest.approx(0.65)
    assert simulate_sets(1, 1, tiebreak_a=0, draws=10) == {"6-7": 1.0}


@pytest.mark.parametrize("first", ["A", "B"])
def test_sampling_against_exact_scores(first):
    exact = SetModel().compute_set_distribution(0.79, 0.64, first)
    sample = simulate_sets(0.79, 0.64, first=first, draws=40000)
    assert sum(exact.values()) == pytest.approx(1)
    assert sample.keys() <= exact.keys()
    for score, p in exact.items():
        assert abs(sample.get(score, 0) - p) < 0.01
