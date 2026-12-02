"""Graph construction consistency tests (module B)."""

import networkx as nx
import numpy as np
import pytest

from graphveil.graph.builder import FacialGraph, build_graph
from graphveil.graph.normalize import kabsch_rotation, normalize_landmarks
from graphveil.graph.temporal import build_temporal_graph
from graphveil.graph.topology import anatomical_68_edges, canonical_edges, delaunay_edges, knn_edges
from graphveil.landmarks.base import LandmarkFrame
from graphveil.landmarks.synthetic import rotation_matrix


def test_anatomical_topology_is_connected_and_canonical(edges):
    assert np.all(edges[:, 0] < edges[:, 1])
    assert len(np.unique(edges, axis=0)) == len(edges)
    g = nx.Graph()
    g.add_nodes_from(range(68))
    g.add_edges_from(map(tuple, edges))
    assert nx.is_connected(g)


@pytest.mark.parametrize("builder", [delaunay_edges, lambda r: knn_edges(r, 4)])
def test_generic_topologies_cover_all_nodes(ref, builder):
    e = builder(ref)
    assert set(np.unique(e)) == set(range(68))


def test_canonical_edges_drops_self_loops_and_duplicates():
    e = canonical_edges(np.array([[1, 0], [0, 1], [2, 2], [3, 1]]))
    assert e.tolist() == [[0, 1], [1, 3]]


def test_kabsch_recovers_rotation(rng):
    p = rng.normal(size=(30, 3))
    r = rotation_matrix(25, -10, 40)
    assert np.allclose(kabsch_rotation(p @ r, p), r.T, atol=1e-10)
    assert np.isclose(np.linalg.det(kabsch_rotation(p @ r, p)), 1.0)


def test_normalisation_invariant_to_similarity_transform(gen3d, ref, rng):
    ident = gen3d.identity(3)
    base = gen3d.sample(ident, np.random.default_rng(0), noise=0.0)
    moved = LandmarkFrame(base.points @ rotation_matrix(30, 15, -20).T * 2.7 + np.array([50, -9, 4]))
    a = normalize_landmarks(base.points, ref).points
    b = normalize_landmarks(moved.points, ref).points
    assert np.allclose(a, b, atol=1e-9)
    assert np.isclose(np.linalg.norm(a), np.sqrt(68))


def test_graph_features_invariant_to_pose_2d_inplane(gen2d, ref, edges):
    ident = gen2d.identity(1)
    f1 = gen2d.sample(ident, np.random.default_rng(0), roll=0, noise=0.0)
    f2 = gen2d.sample(ident, np.random.default_rng(0), roll=35, scale=230, translation=(10, 10), noise=0.0)
    g1, g2 = build_graph(f1, edges, ref), build_graph(f2, edges, ref)
    assert np.allclose(g1.x, g2.x, atol=1e-8)
    assert not np.allclose(g1.pose["scale"], g2.pose["scale"])  # pose kept as a separate signal


def test_graph_structure(gen3d, ref, edges):
    g = build_graph(gen3d.sample(gen3d.identity(0), np.random.default_rng(1)), edges, ref)
    g.validate()
    a = g.adjacency()
    assert np.array_equal(a, a.T) and np.all(np.diag(a) == 0)
    assert g.num_undirected_edges == len(edges)
    assert g.x.shape == (68, len(g.node_feature_names)) == (68, 9)
    assert g.edge_attr.shape == (2 * len(edges), 4)
    # edge attributes of (i,j) and (j,i): same length, opposite direction
    k = len(edges)
    assert np.allclose(g.edge_attr[:k, 0], g.edge_attr[k:, 0])
    assert np.allclose(g.edge_attr[:k, 1:3], -g.edge_attr[k:, 1:3])


def test_networkx_conversion_preserves_attributes(gen2d, ref, edges):
    g = build_graph(gen2d.sample(gen2d.identity(0), np.random.default_rng(1)), edges, ref)
    nxg = g.to_networkx()
    assert nxg.number_of_nodes() == 68 and nxg.number_of_edges() == len(edges)
    i, j = map(int, edges[0])
    assert np.isclose(nxg.edges[i, j]["length"], np.linalg.norm(g.positions[j] - g.positions[i]))


def test_serialisation_roundtrip(tmp_path, gen3d, ref, edges):
    g = build_graph(gen3d.sample(gen3d.identity(0), np.random.default_rng(1)), edges, ref)
    path = tmp_path / "g.npz"
    g.save(path)
    h = FacialGraph.load(path)
    assert np.array_equal(g.x, h.x) and np.array_equal(g.edge_index, h.edge_index)
    assert h.node_feature_names == g.node_feature_names


def test_validate_rejects_bad_graphs(gen2d, ref, edges):
    g = build_graph(gen2d.sample(gen2d.identity(0), np.random.default_rng(1)), edges, ref)
    g.edge_index = g.edge_index[:, :-1]
    g.edge_attr = g.edge_attr[:-1]
    with pytest.raises(ValueError, match="undirected"):
        g.validate()


def test_rejects_invalid_landmarks():
    with pytest.raises(ValueError):
        LandmarkFrame(np.full((68, 2), np.nan))
    with pytest.raises(ValueError):
        LandmarkFrame(np.zeros((68, 4)))


def test_rejects_mismatched_reference(gen2d, ref, edges):
    f = LandmarkFrame(gen2d.sample(gen2d.identity(0), np.random.default_rng(0)).points[:60])
    with pytest.raises(ValueError):
        build_graph(f, edges, ref)


def test_temporal_graph(gen3d, ref, edges):
    frames = gen3d.sequence(gen3d.identity(2), np.random.default_rng(0), n_frames=5, blink_at=2)
    tg = build_temporal_graph(frames, edges, ref)
    assert tg.x.shape[0] == 5 * 68
    assert tg.temporal_edge_index.shape[1] == 2 * 4 * 68
    assert tg.spatial_edge_index.max() < 5 * 68
    traj = tg.node_trajectories()
    assert traj.shape == (5, 68, 3)
    # blink: upper eyelid of right eye moves down then back up
    upper_y = traj[:, 37, 1]
    assert upper_y[2] < upper_y[0] and upper_y[2] < upper_y[4]


def test_temporal_rejects_non_increasing_time(gen2d, ref, edges):
    f = gen2d.sample(gen2d.identity(0), np.random.default_rng(0))
    with pytest.raises(ValueError):
        build_temporal_graph([f, f], edges, ref)


def test_visualisation_writes_png(tmp_path, gen2d, ref, edges):
    from graphveil.graph.visualize import plot_graph

    g = build_graph(gen2d.sample(gen2d.identity(0), np.random.default_rng(1)), edges, ref)
    out = plot_graph(g, tmp_path / "g.png")
    assert out.exists() and out.stat().st_size > 1000
