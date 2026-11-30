"""Traffic congestion analysis with the Bellman-Ford algorithm (manual)."""
from __future__ import annotations

from typing import Dict, List, Optional

from graph_manager import Adjacency, fmt_cost, parse_cost
from route_planner import INF, reconstruct_path


def bellman_ford(adj: Adjacency, source: str, target: Optional[str] = None,
                 record_steps: bool = True) -> dict:
    """Bellman-Ford single-source shortest paths.

    Idea: relax EVERY edge, and repeat this V-1 times.  After pass k, all
    shortest paths that use at most k roads are correct.  A road of an
    undirected network is treated as two directed edges (u->v and v->u).
    A final extra pass detects negative cycles (cannot happen here because
    road costs are positive, but the check keeps the algorithm complete).
    The loop stops early when a whole pass changes nothing.

    Time complexity : O(V * E)
    Space complexity: O(V + E)  (distance table + the directed edge list)

    Returns a dict with: dist, previous, steps, pass_summaries, passes_run,
    negative_cycle, path, cost, reachable.
    """
    if source not in adj:
        raise ValueError(f"Unknown source intersection: {source}")
    if target is not None and target not in adj:
        raise ValueError(f"Unknown destination intersection: {target}")

    directed_edges = [(u, v, w) for u, nbrs in adj.items() for v, w in nbrs.items()]
    dist = {node: INF for node in adj}
    previous: Dict[str, Optional[str]] = {node: None for node in adj}
    dist[source] = 0.0
    steps: List[dict] = []
    pass_summaries: List[dict] = []
    passes_run = 0

    for pass_no in range(1, len(adj)):          # at most V - 1 passes
        passes_run = pass_no
        relaxations = 0
        for u, v, w in directed_edges:
            # Relaxation: can we reach v more cheaply by going through u?
            if dist[u] < INF and dist[u] + w < dist[v]:
                old = dist[v]
                dist[v] = dist[u] + w
                previous[v] = u
                relaxations += 1
                if record_steps:
                    steps.append({
                        "Pass": pass_no,
                        "Edge Relaxed": f"{u} → {v} (cost {fmt_cost(w)})",
                        "Old Distance": fmt_cost(old),
                        "New Distance": fmt_cost(dist[v]),
                    })
        if record_steps:
            pass_summaries.append({
                "Pass": pass_no,
                "Edges Relaxed": relaxations,
                "Distances After Pass": ", ".join(f"{n}={fmt_cost(d)}" for n, d in dist.items()),
            })
        if relaxations == 0:                     # nothing changed -> finished
            break

    # Extra pass: any further improvement means a negative cycle
    negative_cycle = any(dist[u] < INF and dist[u] + w < dist[v] for u, v, w in directed_edges)

    path: List[str] = []
    cost: Optional[float] = None
    reachable = False
    if target is not None and dist[target] < INF and not negative_cycle:
        path = reconstruct_path(previous, source, target)
        cost = dist[target]
        reachable = True

    return {
        "source": source, "target": target, "dist": dist, "previous": previous,
        "steps": steps, "pass_summaries": pass_summaries, "passes_run": passes_run,
        "negative_cycle": negative_cycle, "path": path, "cost": cost,
        "reachable": reachable,
    }


def compare_congestion(adj: Adjacency, source: str, destination: str,
                       road_u: str, road_v: str, new_cost: float) -> dict:
    """Run Bellman-Ford before and after raising the cost of one road.

    Raises ValueError for invalid input (unknown nodes/road, bad cost).
    """
    if source not in adj or destination not in adj:
        raise ValueError("Source and destination must be intersections of the network.")
    if source == destination:
        raise ValueError("Source and destination are the same intersection.")
    if road_v not in adj.get(road_u, {}):
        raise ValueError("The selected road does not exist.")
    ok, parsed = parse_cost(new_cost)
    if not ok:
        raise ValueError(str(parsed))
    new_cost = float(parsed)

    original = bellman_ford(adj, source, destination)

    congested_adj = {node: dict(nbrs) for node, nbrs in adj.items()}
    congested_adj[road_u][road_v] = new_cost
    congested_adj[road_v][road_u] = new_cost
    updated = bellman_ford(congested_adj, source, destination)

    result = {
        "original": original, "updated": updated, "road": (road_u, road_v),
        "original_road_cost": adj[road_u][road_v], "new_road_cost": new_cost,
        "reachable": original["reachable"] and updated["reachable"],
    }
    if result["reachable"]:
        difference = updated["cost"] - original["cost"]
        percent = difference / original["cost"] * 100 if original["cost"] > 0 else 0.0
        result.update({
            "difference": difference,
            "percent_increase": percent,
            "route_changed": original["path"] != updated["path"],
            "road_on_original_route": any(
                {a, b} == {road_u, road_v}
                for a, b in zip(original["path"], original["path"][1:])
            ),
        })
    return result
