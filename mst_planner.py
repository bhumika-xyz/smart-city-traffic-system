"""Infrastructure planning with Prim's and Kruskal's MST algorithms (manual)."""
from __future__ import annotations

import heapq
from typing import List, Optional, Tuple

from graph_manager import Adjacency, Edge, fmt_cost


class DisjointSet:
    """Union-Find structure with path compression and union by rank."""

    def __init__(self, items):
        self.parent = {item: item for item in items}
        self.rank = {item: 0 for item in items}

    def find(self, item: str) -> str:
        """Return the representative (root) of the set containing item."""
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:         # path compression
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: str, b: str) -> bool:
        """Merge the sets of a and b. Returns False if they were already joined."""
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return False
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a             # attach smaller tree under larger
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1
        return True


def prim(adj: Adjacency, start: Optional[str] = None, record_steps: bool = True) -> dict:
    """Prim's algorithm: grow ONE tree from a start node.

    Idea: keep a min-heap of roads leaving the tree; repeatedly take the
    cheapest one that reaches a node outside the tree and add it.

    Time complexity : O(E log V)  (binary heap holds at most 2E entries,
                      and log(2E) = O(log V))
    Space complexity: O(V + E)    (heap + tree)

    Returns a dict with: edges, total_cost, steps, is_spanning.
    """
    if not adj:
        raise ValueError("The network has no intersections.")
    start = start if start is not None else next(iter(adj))
    if start not in adj:
        raise ValueError(f"Unknown starting intersection: {start}")

    in_tree = {start}
    heap: List[Tuple[float, str, str]] = [(w, start, v) for v, w in adj[start].items()]
    heapq.heapify(heap)
    chosen: List[Edge] = []
    total = 0.0
    steps: List[dict] = []

    while heap and len(in_tree) < len(adj):
        cost, u, v = heapq.heappop(heap)         # cheapest road leaving the tree
        if v in in_tree:                         # would form a cycle -> skip
            continue
        in_tree.add(v)
        chosen.append((u, v, cost))
        total += cost
        if record_steps:
            steps.append({
                "Step": len(chosen),
                "Road Added": f"{u} — {v}",
                "Cost": fmt_cost(cost),
                "Nodes In Tree": len(in_tree),
                "Running Total": fmt_cost(total),
            })
        for neighbour, weight in adj[v].items():
            if neighbour not in in_tree:
                heapq.heappush(heap, (weight, v, neighbour))

    return {"algorithm": "Prim", "edges": chosen, "total_cost": total, "steps": steps,
            "is_spanning": len(in_tree) == len(adj)}


def kruskal(adj: Adjacency, record_steps: bool = True) -> dict:
    """Kruskal's algorithm: sort all roads, add the cheapest that make no cycle.

    A Disjoint Set (Union-Find) tells us in almost O(1) time whether two
    intersections are already connected.

    Time complexity : O(E log E)  (sorting dominates; the union-find work is
                      O(E * alpha(V)), practically constant per road)
    Space complexity: O(V + E)    (sorted edge list + union-find tables)

    Returns a dict with: edges, total_cost, steps, is_spanning.
    """
    if not adj:
        raise ValueError("The network has no intersections.")

    all_roads: List[Edge] = [(u, v, w) for u, nbrs in adj.items() for v, w in nbrs.items() if u < v]
    all_roads.sort(key=lambda road: (road[2], road[0], road[1]))   # by cost

    sets = DisjointSet(adj.keys())
    chosen: List[Edge] = []
    total = 0.0
    steps: List[dict] = []

    for u, v, cost in all_roads:
        if len(chosen) == len(adj) - 1:          # tree complete
            break
        if sets.union(u, v):                     # different components -> accept
            chosen.append((u, v, cost))
            total += cost
            decision = "Accepted"
        else:
            decision = "Rejected (cycle)"
        if record_steps:
            steps.append({
                "Step": len(steps) + 1,
                "Road Considered": f"{u} — {v}",
                "Cost": fmt_cost(cost),
                "Decision": decision,
                "Running Total": fmt_cost(total),
            })

    return {"algorithm": "Kruskal", "edges": chosen, "total_cost": total, "steps": steps,
            "is_spanning": len(chosen) == len(adj) - 1}
