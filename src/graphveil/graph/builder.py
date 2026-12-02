"""Facial graph G = (V, E, X, A) construction, validation, conversion and serialisation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from graphveil.graph.normalize import NormalizedLandmarks, center_and_scale, normalize_landmarks
from graphveil.landmarks.base import LandmarkFrame

SCHEMA_VERSION = 1

NODE_FEATURE_NAMES_2D = ["x", "y", "r_centroid", "mean_edge_len", "dev_x", "dev_y", "degree"]
NODE_FEATURE_NAMES_3D = ["x", "y", "z", "r_centroid", "mean_edge_len", "dev_x", "dev_y", "dev_z", "degree"]


@dataclass
class FacialGraph:
    """Facial landmark graph.

    Attributes:
        x: (N, F) node features X.
        edge_index: (2, 2E) directed edge list, both directions of every undirected edge
            (PyTorch Geometric convention).
        edge_attr: (2E, A) edge attributes aligned with edge_index.
        positions: (N, d) normalised coordinates (for visualisation).
        node_feature_names / edge_feature_names: column labels.
        pose: removed similarity transform (scale, rotation); a pose/liveness signal,
            deliberately excluded from identity features.
    """

    x: NDArray[np.float64]
    edge_index: NDArray[np.int64]
    edge_attr: NDArray[np.float64]
    positions: NDArray[np.float64]
    node_feature_names: list[str]
    edge_feature_names: list[str]
    pose: dict[str, object] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_undirected_edges(self) -> int:
        return int(self.edge_index.shape[1] // 2)

    def adjacency(self) -> NDArray[np.float64]:
        """Dense symmetric adjacency A (no self-loops)."""
        a = np.zeros((self.num_nodes, self.num_nodes))
        a[self.edge_index[0], self.edge_index[1]] = 1.0
        return a

    def validate(self) -> None:
        """Raise ValueError if any structural invariant is violated."""
        n = self.num_nodes
        if self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape (2, E)")
        if self.edge_index.size and (self.edge_index.min() < 0 or self.edge_index.max() >= n):
            raise ValueError("edge_index references a non-existent node")
        if self.edge_attr.shape[0] != self.edge_index.shape[1]:
            raise ValueError("edge_attr rows must match number of directed edges")
        if np.any(self.edge_index[0] == self.edge_index[1]):
            raise ValueError("self-loops are not allowed")
        a = self.adjacency()
        if not np.array_equal(a, a.T):
            raise ValueError("graph must be undirected (symmetric adjacency)")
        if len(self.node_feature_names) != self.x.shape[1]:
            raise ValueError("node feature names do not match feature width")
        if not (np.all(np.isfinite(self.x)) and np.all(np.isfinite(self.edge_attr))):
            raise ValueError("non-finite features")

    def to_networkx(self):  # type: ignore[no-untyped-def]
        """Convert to an undirected networkx.Graph with node/edge attributes (for inspection/plots)."""
        import networkx as nx

        g = nx.Graph()
        for i in range(self.num_nodes):
            g.add_node(i, **{k: float(v) for k, v in zip(self.node_feature_names, self.x[i])},
                       pos=tuple(self.positions[i, :2]))
        for k in range(self.edge_index.shape[1]):
            i, j = int(self.edge_index[0, k]), int(self.edge_index[1, k])
            if i < j:
                g.add_edge(i, j, **{n: float(v) for n, v in zip(self.edge_feature_names, self.edge_attr[k])})
        return g

    def save(self, path: str | Path) -> None:
        """Serialise to .npz (no pickle). Graph features are biometric data: store only with consent."""
        meta = {
            "schema_version": SCHEMA_VERSION,
            "node_feature_names": self.node_feature_names,
            "edge_feature_names": self.edge_feature_names,
            "pose": {k: (np.asarray(v).tolist()) for k, v in self.pose.items()},
        }
        np.savez(Path(path), x=self.x, edge_index=self.edge_index, edge_attr=self.edge_attr,
                 positions=self.positions, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))

    @classmethod
    def load(cls, path: str | Path) -> "FacialGraph":
        with np.load(Path(path), allow_pickle=False) as f:
            meta = json.loads(f["meta"].tobytes().decode())
            if meta.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"unsupported schema version {meta.get('schema_version')}")
            g = cls(x=f["x"], edge_index=f["edge_index"], edge_attr=f["edge_attr"],
                    positions=f["positions"], node_feature_names=meta["node_feature_names"],
                    edge_feature_names=meta["edge_feature_names"], pose=meta["pose"])
        g.validate()
        return g


def _edge_attributes(pos: NDArray[np.float64], src: NDArray[np.int64], dst: NDArray[np.int64]) -> tuple[NDArray[np.float64], list[str]]:
    delta = pos[dst] - pos[src]
    length = np.linalg.norm(delta, axis=1)
    planar = np.linalg.norm(delta[:, :2], axis=1) + 1e-12
    cols = [length, delta[:, 0] / planar, delta[:, 1] / planar]
    names = ["length", "cos_theta", "sin_theta"]
    if pos.shape[1] == 3:
        cols.append(np.arctan2(delta[:, 2], planar))
        names.append("elevation")
    return np.stack(cols, axis=1), names


def build_graph(frame: LandmarkFrame, edges: NDArray[np.int64], reference: NDArray[np.float64],
                align_rotation: bool = True) -> FacialGraph:
    """Build a FacialGraph from one landmark frame.

    Args:
        frame: detected landmarks.
        edges: (E, 2) undirected edge list (see graph.topology).
        reference: (N, >=d) canonical shape used for Procrustes alignment and deviation features.
        align_rotation: remove head rotation (recommended for identity features).
    """
    d = frame.dim
    if reference.shape[0] != frame.n_points:
        raise ValueError("reference and frame have different landmark counts")
    norm: NormalizedLandmarks = normalize_landmarks(frame.points, reference[:, :d], align_rotation)
    pos = norm.points
    ref_n, _, _ = center_and_scale(reference[:, :d])

    e = np.asarray(edges, dtype=np.int64)
    if e.size == 0 or e.min() < 0 or e.max() >= frame.n_points:
        raise ValueError("edges reference landmarks outside the frame")
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    edge_attr, edge_names = _edge_attributes(pos, src, dst)

    n = frame.n_points
    degree = np.bincount(src, minlength=n).astype(np.float64)
    edge_len_sum = np.bincount(src, weights=edge_attr[:, 0], minlength=n)
    mean_len = np.divide(edge_len_sum, degree, out=np.zeros(n), where=degree > 0)
    r_centroid = np.linalg.norm(pos, axis=1)
    deviation = pos - ref_n
    x = np.column_stack([pos, r_centroid, mean_len, deviation, degree / max(degree.max(), 1.0)])
    names = NODE_FEATURE_NAMES_3D if d == 3 else NODE_FEATURE_NAMES_2D

    g = FacialGraph(x=x, edge_index=np.stack([src, dst]), edge_attr=edge_attr, positions=pos,
                    node_feature_names=list(names), edge_feature_names=edge_names,
                    pose={"scale": norm.scale, "rotation": norm.rotation, "centroid": norm.centroid})
    g.validate()
    return g
