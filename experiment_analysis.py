"""Comparative analysis: times the manually implemented algorithms on random graphs.

No NetworkX algorithm is used here - the experiments run the same functions
that the Streamlit app and the notebook use.
"""
from __future__ import annotations

import random
import time
from typing import Callable, Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from connectivity_module import bfs, dfs
from graph_manager import Adjacency
from mst_planner import kruskal, prim
from route_planner import dijkstra, reconstruct_path
from traffic_analysis import bellman_ford

DEFAULT_SIZES = (10, 25, 50, 100)
DEFAULT_SEED = 42


def generate_random_graph(n: int, seed: int = DEFAULT_SEED, extra_edge_ratio: float = 1.0,
                          max_weight: int = 20) -> Adjacency:
    """Create a reproducible, connected, weighted random graph with n nodes.

    Step 1: build a random spanning tree (node i joins a random earlier node),
            which guarantees the graph is connected.
    Step 2: add about extra_edge_ratio * n additional random roads.
    """
    if n < 2:
        raise ValueError("A network needs at least 2 intersections.")
    rng = random.Random(seed * 1000 + n)         # different graph per size, same every run
    names = [f"N{i:03d}" for i in range(n)]
    adj: Adjacency = {name: {} for name in names}

    def connect(a: str, b: str) -> None:
        weight = float(rng.randint(1, max_weight))
        adj[a][b] = weight
        adj[b][a] = weight

    for i in range(1, n):
        connect(names[i], names[rng.randrange(i)])

    wanted_extra = min(int(extra_edge_ratio * n), n * (n - 1) // 2 - (n - 1))
    added, attempts = 0, 0
    while added < wanted_extra and attempts < 50 * n:
        attempts += 1
        a, b = rng.sample(names, 2)
        if b not in adj[a]:
            connect(a, b)
            added += 1
    return adj


def count_roads(adj: Adjacency) -> int:
    """Number of undirected roads in an adjacency list."""
    return sum(len(nbrs) for nbrs in adj.values()) // 2


def time_function(func: Callable[[], object], repeats: int) -> Tuple[float, object]:
    """Run func() `repeats` times; return (mean time in milliseconds, last result)."""
    timings = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = func()
        timings.append((time.perf_counter() - start) * 1000)
    return float(np.mean(timings)), result


def run_experiments(sizes: Sequence[int] = DEFAULT_SIZES, seed: int = DEFAULT_SEED,
                    repeats: int = 10) -> Dict[str, pd.DataFrame]:
    """Run all three comparisons for every graph size.

    Returns DataFrames: 'traversal' (BFS vs DFS), 'shortest_path'
    (Dijkstra vs Bellman-Ford), 'mst' (Prim vs Kruskal) and 'summary'.
    Route experiments go from the first to the last node of the graph.
    """
    traversal_rows, path_rows, mst_rows = [], [], []

    for n in sizes:
        adj = generate_random_graph(n, seed)
        roads = count_roads(adj)
        source, target = next(iter(adj)), list(adj)[-1]

        # ---- BFS vs DFS (steps are not recorded so only the algorithm is timed)
        bfs_ms, bfs_res = time_function(lambda: bfs(adj, source, record_steps=False), repeats)
        dfs_ms, dfs_res = time_function(lambda: dfs(adj, source, record_steps=False), repeats)
        traversal_rows.append({
            "Intersections": n, "Roads": roads,
            "BFS Time (ms)": bfs_ms, "DFS Time (ms)": dfs_ms,
            "BFS Nodes Visited": len(bfs_res["order"]), "DFS Nodes Visited": len(dfs_res["order"]),
            "BFS Route Length (roads)": bfs_res["level"][target],
            "DFS Route Length (roads)": dfs_res["depth"][target],
        })

        # ---- Dijkstra vs Bellman-Ford (full single-source run, no early stop)
        dij_ms, dij_res = time_function(lambda: dijkstra(adj, source, record_steps=False), repeats)
        bf_ms, bf_res = time_function(lambda: bellman_ford(adj, source, record_steps=False), repeats)
        dij_cost, bf_cost = dij_res["dist"][target], bf_res["dist"][target]
        path_rows.append({
            "Intersections": n, "Roads": roads,
            "Dijkstra Time (ms)": dij_ms, "Bellman-Ford Time (ms)": bf_ms,
            "Dijkstra Route Cost": dij_cost, "Bellman-Ford Route Cost": bf_cost,
            "Route Length (roads)": len(reconstruct_path(dij_res["previous"], source, target)) - 1,
            "Bellman-Ford Passes": bf_res["passes_run"],
            "Costs Match": bool(np.isclose(dij_cost, bf_cost)),
        })

        # ---- Prim vs Kruskal
        prim_ms, prim_res = time_function(lambda: prim(adj, record_steps=False), repeats)
        kru_ms, kru_res = time_function(lambda: kruskal(adj, record_steps=False), repeats)
        mst_rows.append({
            "Intersections": n, "Roads": roads,
            "Prim Time (ms)": prim_ms, "Kruskal Time (ms)": kru_ms,
            "Prim MST Cost": prim_res["total_cost"], "Kruskal MST Cost": kru_res["total_cost"],
            "MST Roads": len(prim_res["edges"]),
            "Costs Match": bool(np.isclose(prim_res["total_cost"], kru_res["total_cost"])),
        })

    traversal = pd.DataFrame(traversal_rows)
    shortest = pd.DataFrame(path_rows)
    mst = pd.DataFrame(mst_rows)
    summary = pd.DataFrame({
        "Intersections": traversal["Intersections"], "Roads": traversal["Roads"],
        "BFS (ms)": traversal["BFS Time (ms)"], "DFS (ms)": traversal["DFS Time (ms)"],
        "Dijkstra (ms)": shortest["Dijkstra Time (ms)"],
        "Bellman-Ford (ms)": shortest["Bellman-Ford Time (ms)"],
        "Prim (ms)": mst["Prim Time (ms)"], "Kruskal (ms)": mst["Kruskal Time (ms)"],
    })
    for frame in (traversal, shortest, mst, summary):
        time_columns = [c for c in frame.columns if "Time" in c or c.endswith("(ms)")]
        frame[time_columns] = frame[time_columns].round(4)
    return {"traversal": traversal, "shortest_path": shortest, "mst": mst, "summary": summary}


def plot_comparison(df: pd.DataFrame, col_a: str, col_b: str, label_a: str, label_b: str,
                    title: str):
    """Grouped bar chart of two timing columns against the number of intersections."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(df))
    width = 0.38
    bars_a = ax.bar(x - width / 2, df[col_a], width, label=label_a, color="#2a6f97")
    bars_b = ax.bar(x + width / 2, df[col_b], width, label=label_b, color="#f4a261")
    ax.bar_label(bars_a, fmt="%.3f", fontsize=8, padding=2)
    ax.bar_label(bars_b, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n({r} roads)" for n, r in zip(df["Intersections"], df["Roads"])])
    ax.set_xlabel("Number of intersections")
    ax.set_ylabel("Mean execution time (ms)")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
