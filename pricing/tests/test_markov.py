import pytest
from tennis_sim import GameModel


@pytest.mark.parametrize("p", [0, 0.3, 0.5, 0.65, 1])
def test_complement(p):
    model = GameModel()
    assert model.prob_hold(p) + model.prob_hold(1 - p) == pytest.approx(1)


def test_deuce_renewal():
    assert GameModel().prob_hold(0.6) == pytest.approx(0.7357292307692308)
