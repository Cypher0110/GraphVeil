"""Graph topologies over facial landmarks."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _chain(idx: list[int], closed: bool = False) -> list[tuple[int, int]]:
    edges = list(zip(idx[:-1], idx[1:]))
    if closed:
        edges.append((idx[-1], idx[0]))
    return edges


def anatomical_68_edges() -> NDArray[np.int64]:
    """Anatomical topology for the 68-point iBUG convention.

    Contour chains (jaw, brows, nose, eyes, lips) plus cross-region links that encode
    inter-feature geometry (eye-brow, eye-nose, nose-mouth, mouth-jaw, jaw-brow).
    Returns an (E, 2) array of undirected edges with i < j, sorted and unique.
    """
    e: list[tuple[int, int]] = []
    e += _chain(list(range(0, 17)))
    e += _chain(list(range(17, 22)))
    e += _chain(list(range(22, 27)))
    e += _chain(list(range(27, 31)))
    e += _chain(list(range(31, 36)))
    e += _chain(list(range(36, 42)), closed=True)
    e += _chain(list(range(42, 48)), closed=True)
    e += _chain(list(range(48, 60)), closed=True)
    e += _chain(list(range(60, 68)), closed=True)
    e += [
        (17, 36), (19, 37), (21, 39), (22, 42), (24, 44), (26, 45),   # brow-eye
        (21, 27), (22, 27), (39, 27), (42, 27),                         # brows/eyes-bridge
        (30, 33), (31, 48), (35, 54), (33, 51),                         # nose-mouth
        (48, 60), (51, 62), (54, 64), (57, 66),                         # outer-inner lip
        (57, 8), (48, 5), (54, 11),                                     # mouth-jaw
        (0, 17), (16, 26), (0, 36), (16, 45), (2, 31), (14, 35),        # jaw-face
        (39, 42),                                                       # inter-ocular
    ]
    return canonical_edges(np.array(e, dtype=np.int64))


def delaunay_edges(reference: NDArray[np.float64]) -> NDArray[np.int64]:
    """Edges of the 2D Delaunay triangulation of a reference shape (works for any N, e.g. 468)."""
    from scipy.spatial import Delaunay  # lazy: optional dependency

    tri = Delaunay(np.asarray(reference)[:, :2])
    e = []
    for a, b, c in tri.simplices:
        e += [(a, b), (b, c), (a, c)]
    return canonical_edges(np.array(e, dtype=np.int64))


def knn_edges(reference: NDArray[np.float64], k: int = 4) -> NDArray[np.int64]:
    """Symmetrised k-nearest-neighbour graph over a reference shape."""
    ref = np.asarray(reference)
    dist = np.linalg.norm(ref[:, None, :] - ref[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    nn = np.argsort(dist, axis=1)[:, :k]
    e = [(i, int(j)) for i in range(ref.shape[0]) for j in nn[i]]
    return canonical_edges(np.array(e, dtype=np.int64))


def canonical_edges(edges: NDArray[np.int64]) -> NDArray[np.int64]:
    """Sort endpoints (i<j), drop self-loops and duplicates, sort lexicographically."""
    e = np.sort(np.asarray(edges, dtype=np.int64), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    return np.unique(e, axis=0)
