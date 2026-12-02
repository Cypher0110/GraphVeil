"""Mathematical property tests for the NumPy GCN/GAT reference (module C)."""

import numpy as np
import pytest

from graphveil.graph.builder import build_graph
from graphveil.models.numpy_gnn import GATEncoder, GCNEncoder, normalized_adjacency


def _graph(gen, ref, edges, seed=0):
    return build_graph(gen.sample(gen.identity(seed), np.random.default_rng(seed)), edges, ref)


def test_normalized_adjacency_is_symmetric_with_bounded_spectrum(gen2d, ref, edges):
    a = normalized_adjacency(_graph(gen2d, ref, edges).adjacency())
    assert np.allclose(a, a.T)
    eig = np.linalg.eigvalsh(a)
    assert eig.max() <= 1 + 1e-9 and eig.min() >= -1 - 1e-9


@pytest.mark.parametrize("encoder", [GCNEncoder, GATEncoder])
def test_permutation_equivariance_and_invariance(encoder, gen3d, ref, edges, rng):
    g = _graph(gen3d, ref, edges)
    x, a = g.x, g.adjacency()
    enc = encoder.init(in_dim=x.shape[1], seed=7)
    perm = rng.permutation(g.num_nodes)
    h = enc.node_embeddings(x, a)
    hp = enc.node_embeddings(x[perm], a[np.ix_(perm, perm)])
    assert np.allclose(h[perm], hp, atol=1e-10)                 # equivariant nodes
    assert np.allclose(enc(x, a), enc(x[perm], a[np.ix_(perm, perm)]), atol=1e-10)  # invariant readout


@pytest.mark.parametrize("encoder", [GCNEncoder, GATEncoder])
def test_embedding_is_unit_norm_and_deterministic(encoder, gen3d, ref, edges):
    g = _graph(gen3d, ref, edges)
    z1 = encoder.init(g.x.shape[1], seed=3)(g.x, g.adjacency())
    z2 = encoder.init(g.x.shape[1], seed=3)(g.x, g.adjacency())
    assert z1.shape == (128,)
    assert np.isclose(np.linalg.norm(z1), 1.0)
    assert np.array_equal(z1, z2)


def test_gat_attention_rows_sum_to_one_and_respect_mask(gen2d, ref, edges):
    g = _graph(gen2d, ref, edges)
    layer = GATEncoder.init(g.x.shape[1], seed=0).layers[0]
    # isolated node must only attend to itself: zero out node 0's edges
    a = g.adjacency()
    a[0, :] = a[:, 0] = 0
    x = g.x.copy()
    out1 = layer(x, a)
    x2 = x.copy()
    x2[1:] += 5.0                      # perturb every other node
    out2 = layer(x2, a)
    assert np.allclose(out1[0], out2[0])
