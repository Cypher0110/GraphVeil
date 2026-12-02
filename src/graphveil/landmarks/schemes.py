"""Landmark layouts (schemes): which indices are eyes, nose, mouth, and how to map to object space.

Two schemes are supported:
* IBUG68   - the 68-point layout used by the synthetic generator (y up, already object space).
* MEDIAPIPE - MediaPipe Face Landmarker (478 points: 468 mesh + 10 iris). Pixel coordinates
              with y pointing down and z = depth (smaller = closer to the camera).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class LandmarkScheme:
    name: str
    n_graph: int                       # landmarks used for the graph and identity (iris excluded)
    left_eye: tuple[int, ...]          # 6 points p1..p6 for EAR: outer, upper, upper, inner, lower, lower
    right_eye: tuple[int, ...]
    left_eye_outer: int
    right_eye_outer: int
    nose_tip: int
    expression_indices: tuple[int, ...] = field(default=())   # excluded from identity (mouth/lips)
    flip_to_object: bool = False       # True: image coords (y down, z toward camera negative) -> object space

    def graph_points(self, points: Array) -> Array:
        return np.asarray(points, dtype=np.float64)[: self.n_graph]

    def object_space(self, points: Array) -> Array:
        """Right-handed object space: x right, y up, z toward the viewer."""
        p = self.graph_points(points).copy()
        if p.shape[1] == 2:
            p = np.column_stack([p, np.zeros(len(p))])
        if self.flip_to_object:
            p[:, 1] *= -1.0
            p[:, 2] *= -1.0
        return p

    def image_xy(self, points: Array) -> Array:
        return self.graph_points(points)[:, :2]

    def interocular(self, points: Array) -> float:
        p = np.asarray(points, dtype=np.float64)
        return float(np.linalg.norm(p[self.left_eye_outer, :2] - p[self.right_eye_outer, :2]))


IBUG68 = LandmarkScheme(
    name="ibug68", n_graph=68,
    left_eye=(36, 37, 38, 39, 40, 41), right_eye=(42, 43, 44, 45, 46, 47),
    left_eye_outer=36, right_eye_outer=45, nose_tip=30,
    expression_indices=tuple(range(48, 68)),
)


@lru_cache(maxsize=1)
def _mediapipe_lip_indices() -> tuple[int, ...]:
    try:
        from mediapipe.tasks.python.vision import FaceLandmarksConnections as C

        return tuple(sorted({c.start for c in C.FACE_LANDMARKS_LIPS} | {c.end for c in C.FACE_LANDMARKS_LIPS}))
    except Exception:  # mediapipe not installed: identity features then include the lips
        return ()


def mediapipe_scheme() -> LandmarkScheme:
    return LandmarkScheme(
        name="mediapipe478", n_graph=468,
        # MediaPipe Face Mesh EAR points (outer, upper, upper, inner, lower, lower)
        left_eye=(33, 160, 158, 133, 153, 144), right_eye=(263, 387, 385, 362, 380, 373),
        left_eye_outer=33, right_eye_outer=263, nose_tip=1,
        expression_indices=_mediapipe_lip_indices(), flip_to_object=True,
    )


@lru_cache(maxsize=1)
def mediapipe_mesh_edges() -> NDArray[np.int64]:
    """MediaPipe's 468-point face tessellation as an (E, 2) canonical edge list."""
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C

    from graphveil.graph.topology import canonical_edges

    e = np.array([(c.start, c.end) for c in C.FACE_LANDMARKS_TESSELATION], dtype=np.int64)
    e = e[(e < 468).all(axis=1)]
    return canonical_edges(e)


def edges_for(scheme: LandmarkScheme, reference: Array | None = None) -> NDArray[np.int64]:
    """Best available topology for a scheme (anatomical/tessellation, else Delaunay)."""
    from graphveil.graph.topology import anatomical_68_edges, delaunay_edges

    if scheme.name == "ibug68":
        return anatomical_68_edges()
    try:
        return mediapipe_mesh_edges()
    except Exception:
        if reference is None:
            raise
        return delaunay_edges(reference)


EdgeFn = Callable[[], NDArray[np.int64]]
