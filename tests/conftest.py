import pytest

from tactiq import synthetic
from tactiq.analysis import match


@pytest.fixture(scope="session")
def sim():
    """Two minutes of simulated play; the second half differs on purpose (team 1 defends 8 m
    higher, team 0's passes fail more often)."""
    return synthetic.simulate(seconds=120, seed=7)


@pytest.fixture(scope="session")
def folder(sim, tmp_path_factory):
    return synthetic.as_tracking_folder(sim, tmp_path_factory.mktemp("sim"))


@pytest.fixture(scope="session")
def analysis(folder):
    return match.analyse(folder, writer="rules")
