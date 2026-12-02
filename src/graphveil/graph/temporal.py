"""Spatio-temporal facial graph: per-frame spatial graphs linked by temporal edges."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from graphveil.graph.builder import FacialGraph, build_graph
from graphveil.landmarks.base import LandmarkFrame


@dataclass
class TemporalFacialGraph:
    """T stacked spatial graphs. Node (i, t) has flat index t * N + i.

    Spatial edges carry the per-frame edge attributes; temporal edges (i,t)<->(i,t+1)
    carry the landmark displacement and dt. `frames` keeps the per-frame graphs.
    """

    frames: list[FacialGraph]
    x: NDArray[np.float64]
    spatial_edge_index: NDArray[np.int64]
    temporal_edge_index: NDArray[np.int64]
    temporal_edge_attr: NDArray[np.float64]
    timestamps: NDArray[np.float64]

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    def node_trajectories(self) -> NDArray[np.float64]:
        """(T, N, d) normalised landmark positions over time."""
        return np.stack([f.positions for f in self.frames])


def build_temporal_graph(frames: list[LandmarkFrame], edges: NDArray[np.int64],
                         reference: NDArray[np.float64]) -> TemporalFacialGraph:
    if len(frames) < 2:
        raise ValueError("temporal graph needs at least two frames")
    ts = np.array([f.timestamp for f in frames])
    if np.any(np.diff(ts) <= 0):
        raise ValueError("frame timestamps must be strictly increasing")
    graphs = [build_graph(f, edges, reference) for f in frames]
    n = graphs[0].num_nodes
    spatial = np.concatenate([g.edge_index + t * n for t, g in enumerate(graphs)], axis=1)
    src, dst, attr = [], [], []
    for t in range(len(graphs) - 1):
        disp = graphs[t + 1].positions - graphs[t].positions
        dt = ts[t + 1] - ts[t]
        for i in range(n):
            a, b = t * n + i, (t + 1) * n + i
            row = np.concatenate([disp[i], [dt]])
            src += [a, b]
            dst += [b, a]
            attr += [row, np.concatenate([-disp[i], [dt]])]
    return TemporalFacialGraph(
        frames=graphs,
        x=np.concatenate([g.x for g in graphs]),
        spatial_edge_index=spatial,
        temporal_edge_index=np.array([src, dst], dtype=np.int64),
        temporal_edge_attr=np.array(attr),
        timestamps=ts,
    )
