"""Graph visualisation with NetworkX + Matplotlib (headless-safe)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

from graphveil.graph.builder import FacialGraph  # noqa: E402


def plot_graph(graph: FacialGraph, path: str | Path, title: str = "Facial landmark graph",
               color_by: str = "mean_edge_len") -> Path:
    """Render nodes coloured by a node feature and edges as lines. Image y-axis points down."""
    g = graph.to_networkx()
    pos = nx.get_node_attributes(g, "pos")  # normalised frame, y axis up
    values = [g.nodes[i][color_by] for i in g.nodes]
    fig, ax = plt.subplots(figsize=(5, 5.5), dpi=150)
    nx.draw_networkx_edges(g, pos, ax=ax, width=0.8, edge_color="#8a8f98")
    nodes = nx.draw_networkx_nodes(g, pos, ax=ax, node_size=28, node_color=values, cmap="viridis")
    fig.colorbar(nodes, ax=ax, shrink=0.7, label=color_by)
    ax.set_title(f"{title}\n|V|={graph.num_nodes}, |E|={graph.num_undirected_edges}")
    ax.set_aspect("equal")
    ax.axis("off")
    out = Path(path)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
