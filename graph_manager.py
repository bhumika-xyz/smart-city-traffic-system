"""Graph management and visualisation helpers for the Smart City project.

NetworkX is used ONLY to store the road network, keep node positions and draw
the picture.  Every algorithm (Dijkstra, Bellman-Ford, BFS, DFS, Prim,
Kruskal) is implemented manually in its own module and works on the plain
dictionary adjacency list produced by :func:`to_adjacency`.
"""
from __future__ import annotations

import math
import textwrap
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

Adjacency = Dict[str, Dict[str, float]]
Edge = Tuple[str, str, float]

# ----------------------------------------------------------------------------
# Default sample city (12 intersections, 20 roads, all costs positive)
# ----------------------------------------------------------------------------
DEFAULT_POSITIONS: Dict[str, Tuple[float, float]] = {
    "Hospital": (4.0, 9.0),
    "University": (1.0, 7.5),
    "Tech Park": (8.0, 9.5),
    "Airport Road": (11.5, 8.5),
    "Railway Station": (3.5, 6.5),
    "Central Junction": (6.5, 6.0),
    "City Mall": (9.5, 6.8),
    "Residential Area": (0.5, 4.5),
    "Bus Terminal": (3.5, 3.8),
    "Market": (6.5, 3.3),
    "Stadium": (10.0, 4.0),
    "Industrial Area": (4.0, 0.8),
}

DEFAULT_ROADS: List[Edge] = [
    ("Central Junction", "Railway Station", 4),
    ("Central Junction", "City Mall", 6),
    ("Central Junction", "Market", 5),
    ("Central Junction", "Hospital", 8),
    ("Railway Station", "University", 7),
    ("Railway Station", "Hospital", 6),
    ("Railway Station", "Bus Terminal", 5),
    ("University", "Hospital", 9),
    ("University", "Residential Area", 8),
    ("Residential Area", "Bus Terminal", 6),
    ("Bus Terminal", "Industrial Area", 9),
    ("Bus Terminal", "Market", 7),
    ("Market", "Industrial Area", 11),
    ("Market", "Stadium", 6),
    ("City Mall", "Stadium", 5),
    ("City Mall", "Tech Park", 6),
    ("City Mall", "Airport Road", 9),
    ("Tech Park", "Airport Road", 4),
    ("Tech Park", "Hospital", 10),
    ("Stadium", "Airport Road", 8),
]

# Colours used by the drawing function
PATH_COLOR = "#e4572e"
MST_COLOR = "#2a9d8f"
TREE_COLOR = "#6a4c93"
CONGESTED_COLOR = "#d90429"


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def fmt_cost(value: float) -> str:
    """Format a cost nicely: 5.0 -> '5', 5.5 -> '5.5', inf -> '∞'."""
    if value is None:
        return "—"
    if math.isinf(value):
        return "∞"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def create_default_graph() -> nx.Graph:
    """Return a fresh copy of the default sample city network."""
    graph = nx.Graph()
    for name, position in DEFAULT_POSITIONS.items():
        graph.add_node(name, pos=position)
    for u, v, cost in DEFAULT_ROADS:
        graph.add_edge(u, v, weight=float(cost))
    return graph


def parse_cost(value) -> Tuple[bool, Union[float, str]]:
    """Validate a travel cost. Returns (True, float) or (False, error message)."""
    try:
        cost = float(value)
    except (TypeError, ValueError):
        return False, "Travel cost must be a number."
    if math.isnan(cost) or math.isinf(cost):
        return False, "Travel cost must be a finite number."
    if cost <= 0:
        return False, "Travel cost must be greater than zero."
    return True, cost


# ----------------------------------------------------------------------------
# Editing the network
# ----------------------------------------------------------------------------
def add_intersection(graph: nx.Graph, name: str) -> Tuple[bool, str]:
    """Add a new intersection (vertex). Returns (success, message)."""
    name = (name or "").strip()
    if not name:
        return False, "Please enter a name for the intersection."
    if len(name) > 30:
        return False, "Intersection name is too long (maximum 30 characters)."
    if name.lower() in {n.lower() for n in graph.nodes}:
        return False, f"An intersection named '{name}' already exists."
    graph.add_node(name)
    ensure_positions(graph)
    return True, f"Intersection '{name}' added."


def add_road(graph: nx.Graph, u: str, v: str, cost) -> Tuple[bool, str]:
    """Add an undirected road between two existing intersections."""
    if u is None or v is None:
        return False, "Please select both intersections."
    if u == v:
        return False, "A road must connect two different intersections."
    if u not in graph or v not in graph:
        return False, "Both intersections must exist in the network."
    if graph.has_edge(u, v):
        return False, f"A road between {u} and {v} already exists."
    ok, parsed = parse_cost(cost)
    if not ok:
        return False, str(parsed)
    graph.add_edge(u, v, weight=parsed)
    return True, f"Road {u} ↔ {v} added with cost {fmt_cost(parsed)}."


def remove_road(graph: nx.Graph, u: str, v: str) -> Tuple[bool, str]:
    """Remove the road between u and v if it exists."""
    if not graph.has_edge(u, v):
        return False, "That road does not exist."
    graph.remove_edge(u, v)
    return True, f"Road {u} ↔ {v} removed."


def set_road_cost(graph: nx.Graph, u: str, v: str, cost) -> Tuple[bool, str]:
    """Change the cost of an existing road."""
    if not graph.has_edge(u, v):
        return False, "That road does not exist."
    ok, parsed = parse_cost(cost)
    if not ok:
        return False, str(parsed)
    graph[u][v]["weight"] = parsed
    return True, f"Cost of {u} ↔ {v} set to {fmt_cost(parsed)}."


def copy_with_cost(graph: nx.Graph, u: str, v: str, cost: float) -> nx.Graph:
    """Return a copy of the graph in which road (u, v) has a new cost."""
    clone = graph.copy()
    clone[u][v]["weight"] = float(cost)
    return clone


# ----------------------------------------------------------------------------
# Representations
# ----------------------------------------------------------------------------
def to_adjacency(graph: nx.Graph) -> Adjacency:
    """Convert the NetworkX graph to a plain adjacency-list dictionary.

    Nodes and neighbours are sorted once here, so the algorithms themselves
    never need to sort and stay deterministic.
    """
    adjacency: Adjacency = {}
    for node in sorted(graph.nodes):
        adjacency[node] = {
            neighbour: float(graph[node][neighbour]["weight"])
            for neighbour in sorted(graph.neighbors(node))
        }
    return adjacency


def get_edges(graph: nx.Graph) -> List[Edge]:
    """Return every road once as (u, v, cost) with u < v, sorted by name."""
    edges = []
    for u, v, data in graph.edges(data=True):
        a, b = sorted((u, v))
        edges.append((a, b, float(data["weight"])))
    return sorted(edges)


def adjacency_list(graph: nx.Graph) -> Dict[str, List[Tuple[str, float]]]:
    """Adjacency list as {node: [(neighbour, cost), ...]}."""
    return {node: list(nbrs.items()) for node, nbrs in to_adjacency(graph).items()}


def adjacency_matrix(graph: nx.Graph) -> pd.DataFrame:
    """Numeric adjacency matrix: 0 on the diagonal, inf where no direct road."""
    nodes = sorted(graph.nodes)
    size = len(nodes)
    matrix = np.full((size, size), np.inf)
    index = {node: i for i, node in enumerate(nodes)}
    for i in range(size):
        matrix[i][i] = 0.0
    for u, v, data in graph.edges(data=True):
        matrix[index[u]][index[v]] = data["weight"]
        matrix[index[v]][index[u]] = data["weight"]
    return pd.DataFrame(matrix, index=nodes, columns=nodes)


def adjacency_matrix_display(graph: nx.Graph) -> pd.DataFrame:
    """Adjacency matrix as text (∞ for 'no direct road') for nicer display."""
    matrix = adjacency_matrix(graph)
    text = [[fmt_cost(value) for value in row] for row in matrix.to_numpy()]
    return pd.DataFrame(text, index=matrix.index, columns=matrix.columns)


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def ensure_positions(graph: nx.Graph) -> None:
    """Give every node a stored (x, y) position (new nodes go to the right side)."""
    known = [data["pos"] for _, data in graph.nodes(data=True) if "pos" in data]
    max_x = max((p[0] for p in known), default=-1.5)
    mean_y = float(np.mean([p[1] for p in known])) if known else 0.0
    slot = 0
    for node, data in graph.nodes(data=True):
        if "pos" not in data:
            max_x += 1.5
            data["pos"] = (max_x, mean_y + ((slot % 3) - 1) * 2.0)
            slot += 1


def draw_graph(
    graph: nx.Graph,
    path: Optional[Sequence[str]] = None,
    mst_edges: Optional[Sequence[Edge]] = None,
    traversal_order: Optional[Sequence[str]] = None,
    tree_edges: Optional[Sequence[Tuple[str, str]]] = None,
    congested_edge: Optional[Tuple[str, str]] = None,
    title: str = "",
    figsize: Tuple[float, float] = (11, 7),
):
    """Draw the road network with Matplotlib and return the figure.

    path             -> nodes of a route, drawn as thick orange edges
    mst_edges        -> roads of a spanning tree, drawn as thick teal edges
    traversal_order  -> BFS/DFS visiting order, shown as numbers on the nodes
    tree_edges       -> (parent, child) pairs of the BFS/DFS tree
    congested_edge   -> road drawn as a red dashed line
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold")
    if graph.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "The network is empty", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        return fig

    ensure_positions(graph)
    pos = {node: data["pos"] for node, data in graph.nodes(data=True)}
    path = list(path or [])
    order = list(traversal_order or [])

    def key(a, b):
        return frozenset((a, b))

    path_keys = {key(a, b) for a, b in zip(path, path[1:])}
    mst_keys = {key(e[0], e[1]) for e in (mst_edges or [])}
    tree_keys = {key(a, b) for a, b in (tree_edges or [])}
    congested_keys = {key(*congested_edge)} if congested_edge else set()

    # Edges: grey base layer, then highlighted layers on top
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#b0b7c3", width=1.6)
    layers = [
        (tree_keys, TREE_COLOR, 3.5, "solid"),
        (mst_keys, MST_COLOR, 4.0, "solid"),
        (path_keys, PATH_COLOR, 4.5, "solid"),
        (congested_keys, CONGESTED_COLOR, 3.0, "dashed"),
    ]
    for keys, color, width, style in layers:
        edgelist = [(u, v) for u, v in graph.edges if key(u, v) in keys]
        if edgelist:
            nx.draw_networkx_edges(graph, pos, edgelist=edgelist, ax=ax,
                                   edge_color=color, width=width, style=style)

    # Nodes
    cmap = plt.get_cmap("YlOrBr")
    order_index = {node: i for i, node in enumerate(order)}
    node_colors = []
    for node in graph.nodes:
        if order:
            if node not in order_index:
                node_colors.append("#e6e9ef")
            elif order_index[node] == 0:
                node_colors.append("#7bd389")
            else:
                node_colors.append(cmap(0.12 + 0.5 * order_index[node] / max(1, len(order) - 1)))
        elif path:
            if node == path[0]:
                node_colors.append("#7bd389")
            elif node == path[-1]:
                node_colors.append("#ff8f8f")
            elif node in path:
                node_colors.append("#ffd6a5")
            else:
                node_colors.append("#cfe3ff")
        else:
            node_colors.append("#cfe3ff")
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=node_colors, node_size=3000,
                           edgecolors="#1f2d3d", linewidths=1.5)

    labels = {}
    for node in graph.nodes:
        label = textwrap.fill(node, width=11)
        if node in order_index:
            label += f"\n#{order_index[node] + 1}"
        labels[node] = label
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=7.5, font_weight="bold", ax=ax)

    # Edge weights
    edge_labels = {(u, v): fmt_cost(d["weight"]) for u, v, d in graph.edges(data=True)}
    nx.draw_networkx_edge_labels(
        graph, pos, edge_labels=edge_labels, font_size=8, ax=ax, rotate=False,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#c9ced6", alpha=0.95),
    )

    # Legend (only for the highlights that are actually shown)
    handles = []
    if path:
        handles.append(Line2D([0], [0], color=PATH_COLOR, lw=4, label="Shortest route"))
    if mst_keys:
        handles.append(Line2D([0], [0], color=MST_COLOR, lw=4, label="MST road"))
    if tree_keys:
        handles.append(Line2D([0], [0], color=TREE_COLOR, lw=3, label="Traversal tree edge"))
    if congested_keys:
        handles.append(Line2D([0], [0], color=CONGESTED_COLOR, lw=3, ls="--", label="Congested road"))
    if handles:
        ax.legend(handles=handles, loc="lower left", frameon=True, fontsize=9)

    ax.margins(0.08)
    fig.tight_layout()
    return fig
