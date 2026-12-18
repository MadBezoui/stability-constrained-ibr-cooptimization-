"""Shared fixtures.  The Level-1 simulator is compiled once per test session."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from varsens.core.hybrid_dae import Simulator  # noqa: E402
from varsens.models.smib import SMIB  # noqa: E402


@pytest.fixture(scope="session")
def smib():
    """Level-1 grid-forming converter on an infinite bus: model, simulator, nominal parameters, scenario."""
    m = SMIB()
    return dict(model=m, sim=Simulator(m), p=m.p0.copy(), scenario=m.fault_scenario(3.0))


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", default=False,
                     help="also run the slow IEEE-39 tests (needs the raw data, see data/README.md)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--slow") or os.environ.get("VARSENS_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow test: run with --slow or VARSENS_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running IEEE-39 tests (opt in with --slow)")
