# Smart City Traffic Management System

**Smart City Traffic Management and Route Optimization System** – a Design and Analysis of Algorithms (DAA) lab capstone project built with Python and Streamlit.

## Project Overview

A city is modelled as a weighted graph: **intersections are vertices, roads are edges, and the travel cost (distance/time) is the edge weight.** The Streamlit dashboard lets you explore a sample 12-intersection city (or build your own network) and solve real traffic problems with classic graph algorithms. Everything runs offline – no database, login, internet connection or map API is needed.

## Problem Statement

Growing cities need to (1) find the best route between two places, (2) understand how congestion changes the best route, (3) check that every area is reachable, and (4) connect all areas with the cheapest possible road network. This project solves these four problems with graph algorithms and compares their performance on networks of 10, 25, 50 and 100 intersections.

## Objectives

* Model a road network as a weighted graph and display it as a graph, adjacency list and adjacency matrix.
* Implement Dijkstra, Bellman-Ford, BFS, DFS, Prim and Kruskal **manually** (NetworkX is used only for storing and drawing the graph).
* Simulate traffic congestion and show how routes change.
* Compare algorithm running times experimentally and relate them to the theoretical complexity.
* Build a clean, easy-to-demonstrate dashboard.

## Features

* Default sample city with 12 named intersections and 20 roads.
* Add intersections, add roads, remove roads, reset to default.
* Graph drawing with edge weights; highlighted shortest route, MST roads and traversal order.
* Step-by-step tables for every algorithm (useful for viva).
* Friendly warnings for same source/destination, duplicate roads, self-loops, invalid costs, unreachable destinations and disconnected networks.
* Experiments with reproducible random connected graphs (fixed seed) and Matplotlib charts.
* Companion Jupyter notebook and a final project report.

## Algorithms Used

| Algorithm | Used for | File |
|---|---|---|
| **Dijkstra** | Shortest route between two intersections | `route_planner.py` |
| **Bellman-Ford** | Recalculating routes after congestion | `traffic_analysis.py` |
| **BFS** | Level-by-level reachability, fewest roads | `connectivity_module.py` |
| **DFS** | Depth-wise reachability and exploration | `connectivity_module.py` |
| **Prim** | Minimum spanning tree (cheapest infrastructure) | `mst_planner.py` |
| **Kruskal** | Minimum spanning tree with Union-Find | `mst_planner.py` |

## Technologies Used

Python · Streamlit · NetworkX · Matplotlib · Pandas · NumPy · Jupyter Notebook

## Project Structure

```
smart-city-traffic-system/
├── app.py                    # Streamlit dashboard (main application)
├── route_planner.py          # Dijkstra
├── traffic_analysis.py       # Bellman-Ford + congestion comparison
├── connectivity_module.py    # BFS + DFS
├── mst_planner.py            # Prim + Kruskal + Disjoint Set
├── graph_manager.py          # Sample city, editing, adjacency list/matrix, drawing
├── experiment_analysis.py    # Random graphs, timing experiments, charts
├── project_notebook.ipynb    # Notebook companion
├── requirements.txt
├── README.md
├── .gitignore
├── screenshots/              # Put your app screenshots here
└── report/
    └── final_project_report.md
```

## Installation

Python 3.9 or newer is recommended.

```bash
python -m venv venv
```

Activate the virtual environment.

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

Install the requirements:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. To use the notebook run `jupyter notebook project_notebook.ipynb` **from the project folder**.

## How to Use

Use the sidebar to switch between modules.

1. **🏙️ Road Network** – view the graph, adjacency list and adjacency matrix. In *Edit Network* add an intersection, add a road with a travel cost, remove a road, or reset to the default city.
2. **🛣️ Route Planning** – choose a source and destination and press **Find Shortest Route**. The route is highlighted on the map and the *Algorithm Steps* tab shows every Dijkstra step.
3. **🚦 Traffic Analysis** – choose a road, raise its cost with the slider and press **Apply Congestion & Recalculate**. Bellman-Ford shows the original and updated route, cost difference, percentage increase and whether the route changed. You can keep the congestion in the network.
4. **🔍 Network Connectivity** – choose a start intersection and run BFS and/or DFS. See the traversal order, reachable intersections and numbered visiting order on the graph.
5. **🏗️ Infrastructure Planning** – Prim and Kruskal are computed automatically; compare selected roads and total cost. The MST roads are highlighted. The network must be connected.
6. **📊 Algorithm Comparison** – runs the 10/25/50/100-intersection experiments (BFS vs DFS, Dijkstra vs Bellman-Ford, Prim vs Kruskal) with tables and charts.
7. **ℹ️ About Project** – summary of the project and complexities.

## Algorithm Complexity

V = number of intersections, E = number of roads.

| Algorithm | Time | Space | Note about this implementation |
|---|---|---|---|
| BFS | O(V + E) | O(V) | Queue (`deque`) |
| DFS | O(V + E) | O(V) | Recursion |
| Dijkstra | O(V² + E) | O(V) | Linear scan to find the minimum node |
| Bellman-Ford | O(V · E) | O(V + E) | V−1 passes, stops early if nothing changes |
| Prim | O(E log V) | O(V + E) | Binary heap (`heapq`) |
| Kruskal | O(E log E) | O(V + E) | Sorting dominates; Union-Find with path compression and union by rank |

## Experimental Results

`experiment_analysis.py` generates reproducible random connected graphs (fixed seed 42) with **10, 25, 50 and 100 intersections** (a random spanning tree plus about one extra road per intersection, costs 1–20). For each graph it times the manual implementations (mean of several runs, in milliseconds) and records the number of roads and route length:

* **BFS vs DFS** – both visit every node; BFS gives the route with the fewest roads while the DFS route is much longer.
* **Dijkstra vs Bellman-Ford** – both always return the same shortest cost; times differ.
* **Prim vs Kruskal** – both always return the same MST cost.

Exact times depend on your computer, but the graph sizes, road counts, route costs and MST costs are identical on every run because the seed is fixed. A sample run is documented in `report/final_project_report.md`; you can reproduce it in the app (*Algorithm Comparison*) or in the notebook.

## Future Scope

* Directed graphs (one-way roads) and time-dependent traffic.
* A* search and all-pairs shortest paths (Floyd-Warshall).
* Importing real map data and live traffic feeds.
* Importing/exporting road networks as CSV.
* Memory-usage measurements and larger experiments.

## Conclusion

The project shows how fundamental graph algorithms solve practical smart-city problems. Implementing the algorithms manually and showing their steps, results and complexity makes the working of each algorithm clear, and the experiments connect the theory to measured behaviour.
