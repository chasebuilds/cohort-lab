import pytest

from cohort_lab import simulate


@pytest.fixture(scope="session")
def sim_standard():
    return simulate.simulate(4000, seed=11)


@pytest.fixture(scope="session")
def sim_small():
    return simulate.simulate(1200, seed=5, refund_rate=0.02, dup_rate=0.01)
