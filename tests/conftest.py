import os

import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)


@pytest.fixture
def data():
    return lambda name: os.path.join(HERE, "data", name)


@pytest.fixture
def example():
    return lambda name: os.path.join(ROOT, "examples", name)
