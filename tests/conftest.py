import numpy as np
import pytest

from graphveil.graph.topology import anatomical_68_edges
from graphveil.landmarks.synthetic import SyntheticFaceGenerator, reference_shape_68


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def gen3d() -> SyntheticFaceGenerator:
    return SyntheticFaceGenerator(dim=3)


@pytest.fixture
def gen2d() -> SyntheticFaceGenerator:
    return SyntheticFaceGenerator(dim=2)


@pytest.fixture
def ref() -> np.ndarray:
    return reference_shape_68()


@pytest.fixture
def edges() -> np.ndarray:
    return anatomical_68_edges()
