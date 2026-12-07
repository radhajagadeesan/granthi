# tests/conftest.py
import os
import random
import pytest


OPTIMIZATION_OPTION = "--run-optimization"
OPTIMIZATION_ENV = "QPL_RUN_OPTIMIZATION"


def pytest_addoption(parser):
    parser.addoption(
        OPTIMIZATION_OPTION, action="store_true", default=False,
        help="run the slow post-compilation output-optimizer suites "
             "(also enabled by QPL_RUN_OPTIMIZATION=1); reproduce.sh passes it",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "optimization: slow output-optimizer suites; skipped unless "
        f"{OPTIMIZATION_OPTION} or {OPTIMIZATION_ENV}=1 is given",
    )
    config.addinivalue_line(
        "markers", "phase1: marks tests as Phase 1 contract tests"
    )
    config.addinivalue_line(
        "markers", "phase2: marks tests as Phase 2 TenTerm tests"
    )
    config.addinivalue_line(
        "markers", "phase3: marks tests as Phase 3 GOI feedback tests"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "phase4a: marks tests as Phase 4A Extraction++ tests"
    )
    config.addinivalue_line(
        "markers", "regression: marks tests as regression tests for Phase 0-3 lockdown"
    )
    config.addinivalue_line(
        "markers", "phase4b: marks tests as Phase 4B ZX-based extraction tests"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption(OPTIMIZATION_OPTION) or os.environ.get(OPTIMIZATION_ENV) == "1":
        return
    skip = pytest.mark.skip(
        reason=f"output-optimizer suite; run with {OPTIMIZATION_OPTION} "
               f"or {OPTIMIZATION_ENV}=1")
    for item in items:
        if "optimization" in item.keywords:
            item.add_marker(skip)


DEFAULT_SEED = int(os.environ.get("QPL_SEED", "12345"))

@pytest.fixture(scope="session")
def seed():
    return DEFAULT_SEED

@pytest.fixture()
def rng(seed):
    return random.Random(seed)
