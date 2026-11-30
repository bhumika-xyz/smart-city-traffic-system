"""Route planning with Dijkstra's algorithm (implemented manually)."""
from __future__ import annotations

from typing import Dict, List, Optional

from graph_manager import Adjacency, fmt_cost

INF = float("inf")


def reconstruct_path(previous: Dict[str, Optional[str]], source: str, target: str) -> List[str]:
    """Walk the 'previous' pointers backwards from target to source."""
    path = [target]
    while path[-1] != source:
        parent = previous[path[-1]]
        if parent is None:  # target was never reached
            return []
        path.append(parent)
    path.reverse()
    return path


def dijkstra(adj: Adjacency, source: str, target: Optional[str] = None,
             record_steps: bool = True) -> dict:
    """Dijkstra's shortest-path algorithm for non-negative edge weights.

    Idea: repeatedly pick the unvisited node with the smallest known distance,
    mark it final, and relax (try to improve) the distance of its neighbours.
    If ``target`` is given the search stops as soon as the target is finalized.

    Time complexity : O(V^2 + E)  (a linear scan finds the minimum each round,
                      so the V rounds cost O(V^2); every edge is relaxed once)
    Space complexity: O(V)  (distance, previous and visited tables)

    Returns a dict with: dist, previous, visited_order, steps, path, cost,
    reachable.
    """
    if source not in adj:
        raise ValueError(f"Unknown source intersection: {source}")
    if target is not None and target not in adj:
        raise ValueError(f"Unknown destination intersection: {target}")

    dist = {node: INF for node in adj}
    previous: Dict[str, Optional[str]] = {node: None for node in adj}
    dist[source] = 0.0
    visited_order: List[str] = []
    visited = set()
    steps: List[dict] = []

    while len(visited_order) < len(adj):
        # 1. Choose the unvisited node with the smallest known distance
        current = None
        for node in adj:
            if node not in visited and dist[node] < INF:
                if current is None or dist[node] < dist[current]:
                    current = node
        if current is None:  # all remaining nodes are unreachable
            break

        visited.add(current)
        visited_order.append(current)

        # 2. Relax every edge leaving the chosen node
        updates = []
        for neighbour, cost in adj[current].items():
            if neighbour in visited:
                continue
            new_distance = dist[current] + cost
            if new_distance < dist[neighbour]:
                dist[neighbour] = new_distance
                previous[neighbour] = current
                updates.append(f"{neighbour} = {fmt_cost(new_distance)}")

        if record_steps:
            steps.append({
                "Step": len(steps) + 1,
                "Current Node": f"{current} ({fmt_cost(dist[current])})",
                "Updated Distances": ", ".join(updates) if updates else "— (no improvement)",
                "Visited Nodes": ", ".join(visited_order),
                "All Distances": ", ".join(f"{n}={fmt_cost(d)}" for n, d in dist.items()),
            })

        if target is not None and current == target:
            break  # shortest path to the target is final

    path: List[str] = []
    cost: Optional[float] = None
    reachable = False
    if target is not None and dist[target] < INF:
        path = reconstruct_path(previous, source, target)
        cost = dist[target]
        reachable = True

    return {
        "source": source, "target": target, "dist": dist, "previous": previous,
        "visited_order": visited_order, "steps": steps, "path": path,
        "cost": cost, "reachable": reachable,
    }
