"""Network connectivity with Breadth First Search and Depth First Search (manual)."""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional

from graph_manager import Adjacency


def bfs(adj: Adjacency, start: str, record_steps: bool = True) -> dict:
    """Breadth First Search: visit nodes level by level using a queue (FIFO).

    Because nearer nodes are visited first, BFS finds the route with the
    fewest roads (hops) from the start node.

    Time complexity : O(V + E)  (every node is queued once, every edge seen twice)
    Space complexity: O(V)      (queue, visited set, parent table)

    Returns a dict with: order, parent, level, tree_edges, steps, unreachable.
    """
    if start not in adj:
        raise ValueError(f"Unknown starting intersection: {start}")

    visited = {start}
    queue = deque([start])
    order: List[str] = []
    parent: Dict[str, Optional[str]] = {start: None}
    level: Dict[str, int] = {start: 0}
    steps: List[dict] = []

    while queue:
        node = queue.popleft()                   # take the oldest waiting node
        order.append(node)
        discovered = []
        for neighbour in adj[node]:
            if neighbour not in visited:         # first time we see it
                visited.add(neighbour)
                parent[neighbour] = node
                level[neighbour] = level[node] + 1
                queue.append(neighbour)
                discovered.append(neighbour)
        if record_steps:
            steps.append({
                "Step": len(order),
                "Dequeued Node": node,
                "Newly Discovered": ", ".join(discovered) if discovered else "—",
                "Queue After Step": "[" + ", ".join(queue) + "]",
            })

    return {
        "algorithm": "BFS", "start": start, "order": order, "parent": parent,
        "level": level,
        "tree_edges": [(p, n) for n, p in parent.items() if p is not None],
        "steps": steps, "unreachable": [n for n in adj if n not in visited],
    }


def dfs(adj: Adjacency, start: str, record_steps: bool = True) -> dict:
    """Depth First Search: go as deep as possible, then backtrack (recursion/stack).

    Time complexity : O(V + E)
    Space complexity: O(V)  (visited set, parent table and the recursion stack,
                      which can be V levels deep)

    Returns a dict with: order, parent, depth, tree_edges, steps, unreachable.
    """
    if start not in adj:
        raise ValueError(f"Unknown starting intersection: {start}")

    visited = set()
    order: List[str] = []
    parent: Dict[str, Optional[str]] = {start: None}
    depth: Dict[str, int] = {start: 0}
    steps: List[dict] = []
    stack: List[str] = []                        # current recursion path

    def explore(node: str) -> None:
        visited.add(node)
        order.append(node)
        stack.append(node)
        if record_steps:
            steps.append({
                "Step": len(order),
                "Visited Node": node,
                "Reached From": parent[node] if parent[node] else "—",
                "Depth": depth[node],
                "Recursion Stack": " → ".join(stack),
            })
        for neighbour in adj[node]:
            if neighbour not in visited:
                parent[neighbour] = node
                depth[neighbour] = depth[node] + 1
                explore(neighbour)               # go deeper first
        stack.pop()                              # backtrack

    explore(start)

    return {
        "algorithm": "DFS", "start": start, "order": order, "parent": parent,
        "depth": depth,
        "tree_edges": [(p, n) for n, p in parent.items() if p is not None],
        "steps": steps, "unreachable": [n for n in adj if n not in visited],
    }


def is_connected(adj: Adjacency) -> bool:
    """True when every intersection can be reached from every other one."""
    if not adj:
        return False
    first = next(iter(adj))
    return len(bfs(adj, first, record_steps=False)["order"]) == len(adj)
