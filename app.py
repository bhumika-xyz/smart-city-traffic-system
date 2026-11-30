"""Smart City Traffic Management and Route Optimization System.

Main Streamlit application.  Run with:   streamlit run app.py
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import connectivity_module as cm
import experiment_analysis as ea
import graph_manager as gm
import mst_planner as mp
import route_planner as rp
import traffic_analysis as ta

st.set_page_config(page_title="Smart City Traffic System", page_icon="🚦", layout="wide")

CUSTOM_CSS = """
<style>
.hero {background: linear-gradient(90deg, #1b3a5c 0%, #2a6f97 100%); padding: 1.2rem 1.6rem;
       border-radius: 12px; color: white; margin-bottom: 1.2rem;}
.hero h1 {color: white; margin: 0; font-size: 2rem; padding: 0;}
.hero p {color: #d7e6f5; margin: 0.3rem 0 0 0; font-size: 1.05rem;}
[data-testid="stMetric"] {background: rgba(128,128,128,0.08); border: 1px solid rgba(128,128,128,0.25);
       border-radius: 10px; padding: 0.7rem 1rem;}
.route-box {border-left: 5px solid #e4572e; background: rgba(228,87,46,0.08);
       padding: 0.8rem 1rem; border-radius: 6px; font-size: 1.1rem; margin: 0.5rem 0;}
.route-box.alt {border-left-color: #2a9d8f; background: rgba(42,157,143,0.08);}
</style>
"""

# Theoretical complexities (they match the implementations in the .py modules)
COMPLEXITY = {
    "BFS": ("O(V + E)", "O(V)", "Queue; every node queued once, every edge scanned twice"),
    "DFS": ("O(V + E)", "O(V)", "Recursion; recursion stack can be V deep"),
    "Dijkstra": ("O(V² + E)", "O(V)", "Linear scan to find the minimum, so V² dominates"),
    "Bellman-Ford": ("O(V · E)", "O(V + E)", "V-1 passes over all edges (stops early if nothing changes)"),
    "Prim": ("O(E log V)", "O(V + E)", "Binary min-heap (heapq) of roads leaving the tree"),
    "Kruskal": ("O(E log E)", "O(V + E)", "Sorting the roads dominates; Union-Find is almost O(1)"),
}


# ----------------------------------------------------------------------------
# Session-state helpers
# ----------------------------------------------------------------------------
def init_state() -> None:
    """Create the default network the first time the app is opened."""
    if "graph" not in st.session_state:
        st.session_state.graph = gm.create_default_graph()
    st.session_state.setdefault("results", {})
    st.session_state.setdefault("flash", None)


def network_changed() -> None:
    """Forget old algorithm results after the network was edited."""
    st.session_state.results = {}


def set_flash(kind: str, message: str) -> None:
    """Remember a message to show after the next rerun."""
    st.session_state.flash = (kind, message)


def show_flash() -> None:
    flash = st.session_state.get("flash")
    if flash:
        getattr(st, flash[0])(flash[1])
        st.session_state.flash = None


def reset_network() -> None:
    """Callback: restore the default sample city."""
    keep = {"graph", "page", "exp"}
    for key in list(st.session_state.keys()):
        if key not in keep:
            del st.session_state[key]
    st.session_state.graph = gm.create_default_graph()
    st.session_state.results = {}
    st.session_state.flash = ("success", "Network reset to the default sample city.")


# ----------------------------------------------------------------------------
# Small UI helpers
# ----------------------------------------------------------------------------
def route_text(path) -> str:
    return " → ".join(path)


def index_of(options, name: str) -> int:
    return options.index(name) if name in options else 0


def show_figure(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def complexity_box(names) -> None:
    """Expander with the complexity table of the given algorithms."""
    with st.expander("⏱️ Complexity"):
        rows = [{"Algorithm": n, "Time": COMPLEXITY[n][0], "Space": COMPLEXITY[n][1],
                 "Why": COMPLEXITY[n][2]} for n in names]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("V = number of intersections, E = number of roads.")


def need_network(min_nodes: int = 2, min_roads: int = 1) -> bool:
    """Show a friendly warning and return False if the graph is too small."""
    graph = st.session_state.graph
    if graph.number_of_nodes() < min_nodes or graph.number_of_edges() < min_roads:
        st.warning(f"This module needs at least {min_nodes} intersections and {min_roads} road(s). "
                   "Add them in **🏙️ Road Network → Edit Network** or reset the network.")
        return False
    return True


# ----------------------------------------------------------------------------
# Page 1 - Road network
# ----------------------------------------------------------------------------
def page_network() -> None:
    graph = st.session_state.graph
    st.header("🏙️ Road Network")
    st.caption("Vertices = intersections, edges = roads, edge weight = travel cost (distance/time).")

    adj = gm.to_adjacency(graph)
    total_cost = sum(w for _, _, w in gm.get_edges(graph))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Intersections", graph.number_of_nodes())
    c2.metric("Total Roads", graph.number_of_edges())
    c3.metric("Sum of Road Costs", gm.fmt_cost(total_cost))
    c4.metric("Fully Connected?", "Yes" if cm.is_connected(adj) else "No")

    tab_graph, tab_list, tab_matrix, tab_edit = st.tabs(
        ["🗺️ Graph View", "📋 Adjacency List", "🔢 Adjacency Matrix", "✏️ Edit Network"])

    with tab_graph:
        show_figure(gm.draw_graph(graph, title="City Road Network"))
        with st.expander("All intersections"):
            table = pd.DataFrame({"Intersection": list(adj),
                                  "Connected Roads": [len(n) for n in adj.values()]})
            st.dataframe(table, hide_index=True)

    with tab_list:
        st.write("Each intersection followed by its neighbours and the cost of the road to them.")
        columns = st.columns(3)
        for i, (node, neighbours) in enumerate(gm.adjacency_list(graph).items()):
            lines = [f"- {nb} ({gm.fmt_cost(w)})" for nb, w in neighbours] or ["- *(no roads)*"]
            columns[i % 3].markdown(f"**{node}:**\n" + "\n".join(lines))

    with tab_matrix:
        st.write("Entry (row, column) is the direct road cost. **0** on the diagonal, "
                 "**∞** means there is no direct road.")
        if graph.number_of_nodes():
            st.dataframe(gm.adjacency_matrix_display(graph))
        else:
            st.info("The network is empty.")

    with tab_edit:
        edit_network(graph)


def edit_network(graph) -> None:
    nodes = sorted(graph.nodes)
    left, right = st.columns(2)

    with left:
        st.subheader("Add intersection")
        with st.form("add_node_form", clear_on_submit=True):
            name = st.text_input("Intersection name", placeholder="e.g. Metro Station")
            if st.form_submit_button("Add Intersection"):
                ok, msg = gm.add_intersection(graph, name)
                if ok:
                    network_changed()
                    set_flash("success", msg)
                    st.rerun()
                st.error(msg)

        st.subheader("Remove road")
        roads = gm.get_edges(graph)
        if roads:
            road = st.selectbox("Road to remove", [(u, v) for u, v, _ in roads], key="remove_road",
                                format_func=lambda r: f"{r[0]} ↔ {r[1]} (cost {gm.fmt_cost(graph[r[0]][r[1]]['weight'])})")
            if st.button("Remove Road"):
                ok, msg = gm.remove_road(graph, *road)
                network_changed()
                set_flash("success" if ok else "error", msg)
                st.rerun()
        else:
            st.info("There are no roads to remove.")

    with right:
        st.subheader("Add road")
        if len(nodes) < 2:
            st.info("Add at least two intersections first.")
        else:
            with st.form("add_road_form"):
                a = st.selectbox("From", nodes, key="road_from")
                b = st.selectbox("To", nodes, index=min(1, len(nodes) - 1), key="road_to")
                cost = st.number_input("Travel cost (units)", value=5.0, step=1.0, format="%.1f")
                if st.form_submit_button("Add Road"):
                    ok, msg = gm.add_road(graph, a, b, cost)
                    if ok:
                        network_changed()
                        set_flash("success", msg)
                        st.rerun()
                    st.error(msg)

        st.subheader("Reset")
        st.button("Reset to Default Sample City", on_click=reset_network)


# ----------------------------------------------------------------------------
# Page 2 - Route planning (Dijkstra)
# ----------------------------------------------------------------------------
def page_route() -> None:
    graph = st.session_state.graph
    st.header("🛣️ Route Planning — Dijkstra's Algorithm")
    st.info("**Dijkstra's algorithm** repeatedly selects the unvisited node with the smallest known "
            "distance and relaxes its neighboring edges.")
    if not need_network():
        return

    nodes = sorted(graph.nodes)
    c1, c2 = st.columns(2)
    source = c1.selectbox("Source", nodes, index=index_of(nodes, "Residential Area"), key="route_src")
    destination = c2.selectbox("Destination", nodes, index=index_of(nodes, "Stadium"), key="route_dst")

    if st.button("Find Shortest Route", type="primary"):
        if source == destination:
            st.session_state.results.pop("route", None)
            st.warning("Source and destination are the same intersection — the cost is 0. "
                       "Please choose two different intersections.")
        else:
            result = rp.dijkstra(gm.to_adjacency(graph), source, destination)
            st.session_state.results["route"] = result

    result = st.session_state.results.get("route")
    if result:
        if not result["reachable"]:
            st.error(f"No route exists from {result['source']} to {result['target']} — "
                     "they are in disconnected parts of the network.")
            show_figure(gm.draw_graph(graph, title="Road Network"))
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Shortest Route Cost", f"{gm.fmt_cost(result['cost'])} units")
            m2.metric("Roads on Route", len(result["path"]) - 1)
            m3.metric("Intersections Finalized", len(result["visited_order"]))
            st.markdown("**Shortest Route:**")
            st.markdown(f"<div class='route-box'>{route_text(result['path'])}</div>", unsafe_allow_html=True)
            st.markdown(f"**Total Travel Cost:** {gm.fmt_cost(result['cost'])} units")

            tab_map, tab_steps = st.tabs(["🗺️ Route Map", "📑 Algorithm Steps"])
            with tab_map:
                show_figure(gm.draw_graph(graph, path=result["path"],
                                          title=f"Shortest route: {result['source']} → {result['target']}"))
            with tab_steps:
                st.dataframe(pd.DataFrame(result["steps"]).drop(columns=["All Distances"]), hide_index=True)
                with st.expander("Show full distance table after every step"):
                    st.dataframe(pd.DataFrame(result["steps"])[["Step", "Current Node", "All Distances"]],
                                 hide_index=True)
                st.caption("The search stops as soon as the destination is finalized.")
    complexity_box(["Dijkstra"])


# ----------------------------------------------------------------------------
# Page 3 - Traffic analysis (Bellman-Ford)
# ----------------------------------------------------------------------------
def page_traffic() -> None:
    graph = st.session_state.graph
    st.header("🚦 Traffic Analysis — Bellman-Ford Algorithm")
    st.info("**Bellman-Ford** relaxes *every* road V−1 times. Here it recalculates the best route after "
            "a road becomes congested (its travel cost increases).")
    if not need_network():
        return

    nodes = sorted(graph.nodes)
    c1, c2 = st.columns(2)
    source = c1.selectbox("Source", nodes, index=index_of(nodes, "Residential Area"), key="traffic_src")
    destination = c2.selectbox("Destination", nodes, index=index_of(nodes, "Stadium"), key="traffic_dst")

    roads = [(u, v) for u, v, _ in gm.get_edges(graph)]
    default_road = ("Bus Terminal", "Market")
    road = st.selectbox("Select road to congest", roads, key="traffic_road",
                        index=roads.index(default_road) if default_road in roads else 0,
                        format_func=lambda r: f"{r[0]} ↔ {r[1]}")
    original_cost = graph[road[0]][road[1]]["weight"]
    max_cost = float(max(original_cost * 6, original_cost + 20))
    k1, k2 = st.columns(2)
    k1.metric("Original Cost", f"{gm.fmt_cost(original_cost)} units")
    new_cost = k2.slider("Congested cost", min_value=float(original_cost), max_value=max_cost,
                         value=float(min(original_cost * 3, max_cost)), step=1.0,
                         key=f"cong_{road[0]}_{road[1]}_{gm.fmt_cost(original_cost)}")

    if st.button("Apply Congestion & Recalculate", type="primary"):
        if source == destination:
            st.session_state.results.pop("traffic", None)
            st.warning("Source and destination are the same intersection. Please choose two different ones.")
        elif new_cost <= original_cost:
            st.session_state.results.pop("traffic", None)
            st.info("Increase the congested cost above the original cost to simulate congestion.")
        else:
            try:
                st.session_state.results["traffic"] = ta.compare_congestion(
                    gm.to_adjacency(graph), source, destination, road[0], road[1], new_cost)
            except ValueError as error:
                st.error(str(error))

    result = st.session_state.results.get("traffic")
    if not result:
        complexity_box(["Bellman-Ford"])
        return
    if not result["reachable"]:
        st.error("The destination cannot be reached from the source.")
        return

    original, updated = result["original"], result["updated"]
    u, v = result["road"]
    st.markdown(f"**Congested road:** {u} ↔ {v} &nbsp;|&nbsp; Original cost: "
                f"**{gm.fmt_cost(result['original_road_cost'])}** → Congested cost: "
                f"**{gm.fmt_cost(result['new_road_cost'])}**")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original Cost", gm.fmt_cost(original["cost"]))
    m2.metric("Updated Cost", gm.fmt_cost(updated["cost"]), delta=gm.fmt_cost(result["difference"]),
              delta_color="inverse")
    m3.metric("Percentage Increase", f"{result['percent_increase']:.1f}%")
    m4.metric("Route Changed?", "Yes" if result["route_changed"] else "No")

    if result["route_changed"]:
        st.success("Traffic was re-routed: a different path is now cheaper than the congested one.")
    elif result["road_on_original_route"]:
        st.warning("The congested road is on the best route, but no alternative is cheaper, so the route stays the same.")
    else:
        st.info("The congested road is not on the best route, so nothing changes.")

    left, right = st.columns(2)
    left.markdown("##### ORIGINAL ROUTE")
    left.markdown(f"<div class='route-box alt'>{route_text(original['path'])}<br><b>Cost: "
                  f"{gm.fmt_cost(original['cost'])}</b></div>", unsafe_allow_html=True)
    right.markdown("##### UPDATED ROUTE")
    right.markdown(f"<div class='route-box'>{route_text(updated['path'])}<br><b>Cost: "
                   f"{gm.fmt_cost(updated['cost'])}</b></div>", unsafe_allow_html=True)

    congested_graph = gm.copy_with_cost(graph, u, v, result["new_road_cost"])
    with left:
        show_figure(gm.draw_graph(graph, path=original["path"], congested_edge=(u, v),
                                  title="Before congestion", figsize=(8, 6)))
    with right:
        show_figure(gm.draw_graph(congested_graph, path=updated["path"], congested_edge=(u, v),
                                  title="After congestion", figsize=(8, 6)))

    tab_a, tab_b = st.tabs(["Bellman-Ford steps (original)", "Bellman-Ford steps (updated)"])
    for tab, data in ((tab_a, original), (tab_b, updated)):
        with tab:
            st.write(f"Finished after **{data['passes_run']}** pass(es). Negative cycle found: "
                     f"**{'Yes' if data['negative_cycle'] else 'No'}**.")
            st.markdown("**Summary of each pass**")
            st.dataframe(pd.DataFrame(data["pass_summaries"]), hide_index=True)
            with st.expander("Every relaxation (edge-by-edge)"):
                st.dataframe(pd.DataFrame(data["steps"]), hide_index=True)

    if st.button("Keep this congestion in the network"):
        gm.set_road_cost(graph, u, v, result["new_road_cost"])
        network_changed()
        set_flash("success", f"Road {u} ↔ {v} now costs {gm.fmt_cost(result['new_road_cost'])} in the network.")
        st.rerun()
    complexity_box(["Bellman-Ford", "Dijkstra"])


# ----------------------------------------------------------------------------
# Page 4 - Connectivity (BFS + DFS)
# ----------------------------------------------------------------------------
def page_connectivity() -> None:
    graph = st.session_state.graph
    st.header("🔍 Network Connectivity — BFS and DFS")
    if graph.number_of_nodes() == 0:
        st.warning("The network has no intersections. Add some or reset the network.")
        return

    col_bfs, col_dfs = st.columns(2)
    col_bfs.info("**BFS (Breadth First Search)** uses a *queue*. It visits all neighbours first, then "
                 "their neighbours — level by level. It finds routes with the fewest roads.")
    col_dfs.info("**DFS (Depth First Search)** uses a *stack/recursion*. It goes as deep as possible "
                 "along one road, then backtracks. Good for exploring and checking connectivity.")

    nodes = sorted(graph.nodes)
    start = st.selectbox("Select Starting Intersection", nodes, key="trav_start")
    b1, b2, _ = st.columns([1, 1, 4])
    adj = gm.to_adjacency(graph)
    if b1.button("Run BFS"):
        st.session_state.results["BFS"] = cm.bfs(adj, start)
    if b2.button("Run DFS"):
        st.session_state.results["DFS"] = cm.dfs(adj, start)

    tabs = st.tabs(["BFS Result", "DFS Result"])
    for tab, name in zip(tabs, ("BFS", "DFS")):
        with tab:
            result = st.session_state.results.get(name)
            if not result:
                st.info(f"Click **Run {name}** to see the traversal.")
                continue
            st.markdown(f"**{name} Traversal:**")
            st.markdown(f"<div class='route-box alt'>{route_text(result['order'])}</div>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Starting Intersection", result["start"])
            m2.metric("Reachable Intersections", len(result["order"]))
            m3.metric("Unreachable Intersections", len(result["unreachable"]))
            st.write("**Reachable intersections:** " + ", ".join(sorted(result["order"])))
            if result["unreachable"]:
                st.warning("Not reachable from the start: " + ", ".join(result["unreachable"])
                           + ". The network is **not fully connected**.")
            else:
                st.success("Every intersection is reachable — the network is connected.")
            show_figure(gm.draw_graph(graph, traversal_order=result["order"], tree_edges=result["tree_edges"],
                                      title=f"{name} traversal from {result['start']} (numbers = visiting order)"))
            st.markdown("**Traversal steps**")
            st.dataframe(pd.DataFrame(result["steps"]), hide_index=True)
    complexity_box(["BFS", "DFS"])


# ----------------------------------------------------------------------------
# Page 5 - Infrastructure planning (Prim + Kruskal)
# ----------------------------------------------------------------------------
def roads_table(edges) -> pd.DataFrame:
    return pd.DataFrame({"Road": [f"{u} — {v}" for u, v, _ in edges],
                         "Cost": [gm.fmt_cost(w) for _, _, w in edges]})


def page_mst() -> None:
    graph = st.session_state.graph
    st.header("🏗️ Infrastructure Planning — Minimum Spanning Tree")
    st.info("A **minimum spanning tree (MST)** connects every intersection with the cheapest set of roads "
            "and no cycles. **Prim** grows one tree from a start node; **Kruskal** sorts all roads and adds "
            "the cheapest ones that do not create a cycle (using Union-Find).")
    if not need_network(min_nodes=2, min_roads=1):
        return

    adj = gm.to_adjacency(graph)
    if not cm.is_connected(adj):
        reached = set(cm.bfs(adj, next(iter(adj)), record_steps=False)["order"])
        st.warning("The network is not connected, so a single spanning tree does not exist. Connect these "
                   "intersections first: " + ", ".join(n for n in adj if n not in reached)
                   + " (or " + ", ".join(sorted(reached)) + ").")
        return

    nodes = sorted(graph.nodes)
    start = st.selectbox("Prim's starting intersection", nodes, key="prim_start")
    prim_result = mp.prim(adj, start)
    kruskal_result = mp.kruskal(adj)
    full_cost = sum(w for _, _, w in gm.get_edges(graph))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Roads in Network", graph.number_of_edges())
    m2.metric("MST Roads", len(kruskal_result["edges"]))
    m3.metric("MST Cost", gm.fmt_cost(kruskal_result["total_cost"]))
    m4.metric("Saved vs Building All Roads", gm.fmt_cost(full_cost - kruskal_result["total_cost"]))

    left, right = st.columns(2)
    for column, name, result in ((left, "PRIM'S ALGORITHM", prim_result),
                                 (right, "KRUSKAL'S ALGORITHM", kruskal_result)):
        with column:
            st.subheader(name)
            st.markdown("**Selected Roads**")
            st.dataframe(roads_table(result["edges"]), hide_index=True)
            st.markdown(f"**Total Cost:** {gm.fmt_cost(result['total_cost'])}")
            show_figure(gm.draw_graph(graph, mst_edges=result["edges"], title=f"{name.title()} — MST",
                                      figsize=(8, 6)))

    st.subheader("Comparison")
    if math.isclose(prim_result["total_cost"], kruskal_result["total_cost"]):
        st.success(f"✅ Both algorithms produced the same total MST cost: "
                   f"{gm.fmt_cost(prim_result['total_cost'])}")
    else:  # should never happen for a correct implementation
        st.error("The two algorithms gave different costs — please check the implementation.")
    same_roads = {frozenset(e[:2]) for e in prim_result["edges"]} == {frozenset(e[:2]) for e in kruskal_result["edges"]}
    st.caption("Both selected exactly the same roads." if same_roads else
               "The selected roads differ (equal-cost roads can be chosen in a different order), "
               "but the total cost is the same.")

    tab_p, tab_k = st.tabs(["Prim steps", "Kruskal steps"])
    with tab_p:
        st.dataframe(pd.DataFrame(prim_result["steps"]), hide_index=True)
    with tab_k:
        st.dataframe(pd.DataFrame(kruskal_result["steps"]), hide_index=True)
    complexity_box(["Prim", "Kruskal"])


# ----------------------------------------------------------------------------
# Page 6 - Algorithm comparison (experiments)
# ----------------------------------------------------------------------------
def page_compare() -> None:
    st.header("📊 Algorithm Comparison")
    st.write("The manually implemented algorithms are timed on reproducible random connected graphs with "
             "**10, 25, 50 and 100 intersections** (about 2 roads per intersection, costs 1–20).")
    c1, c2, c3 = st.columns([1, 1, 1])
    seed = c1.number_input("Random seed", min_value=0, value=ea.DEFAULT_SEED, step=1)
    repeats = c2.slider("Repetitions per measurement", 1, 50, 10)
    c3.write("")
    run_clicked = c3.button("Run Experiments", type="primary")

    if "exp" not in st.session_state or run_clicked:
        with st.spinner("Running experiments..."):
            st.session_state.exp = ea.run_experiments(seed=int(seed), repeats=int(repeats))
            st.session_state.exp_info = (int(seed), int(repeats))
    data = st.session_state.exp
    st.caption(f"Results for seed = {st.session_state.exp_info[0]}, "
               f"{st.session_state.exp_info[1]} repetitions (mean time per run). "
               "Exact times depend on your computer; the trends do not.")

    tabs = st.tabs(["BFS vs DFS", "Dijkstra vs Bellman-Ford", "Prim vs Kruskal", "Summary"])
    with tabs[0]:
        df = data["traversal"]
        show_figure(ea.plot_comparison(df, "BFS Time (ms)", "DFS Time (ms)", "BFS", "DFS",
                                       "BFS vs DFS — execution time"))
        st.dataframe(df, hide_index=True)
        st.caption("Route Length = number of roads from the first to the last intersection in the "
                   "BFS tree (always the fewest roads) and in the DFS tree (usually longer).")
    with tabs[1]:
        df = data["shortest_path"]
        show_figure(ea.plot_comparison(df, "Dijkstra Time (ms)", "Bellman-Ford Time (ms)", "Dijkstra",
                                       "Bellman-Ford", "Dijkstra vs Bellman-Ford — execution time"))
        st.dataframe(df, hide_index=True)
        if df["Costs Match"].all():
            st.success("Both algorithms found the same shortest route cost on every graph.")
    with tabs[2]:
        df = data["mst"]
        show_figure(ea.plot_comparison(df, "Prim Time (ms)", "Kruskal Time (ms)", "Prim", "Kruskal",
                                       "Prim vs Kruskal — execution time"))
        st.dataframe(df, hide_index=True)
        if df["Costs Match"].all():
            st.success("Prim and Kruskal produced the same MST cost on every graph.")
    with tabs[3]:
        st.dataframe(data["summary"], hide_index=True)
    complexity_box(list(COMPLEXITY))


# ----------------------------------------------------------------------------
# Page 7 - About
# ----------------------------------------------------------------------------
def page_about() -> None:
    st.header("ℹ️ About Project")
    st.markdown("""
**Smart City Traffic Management and Route Optimization System** is a Design and Analysis of Algorithms
(DAA) lab capstone project. A city is modelled as a weighted graph — intersections are vertices, roads are
edges and the travel cost is the edge weight — and classic graph algorithms solve real traffic problems.

| Module | Problem | Algorithm(s) |
|---|---|---|
| Route Planning | Fastest route between two intersections | Dijkstra |
| Traffic Analysis | How does congestion change the best route? | Bellman-Ford |
| Network Connectivity | Which intersections can be reached? | BFS, DFS |
| Infrastructure Planning | Cheapest way to connect the whole city | Prim, Kruskal |
| Algorithm Comparison | How do the algorithms scale? | Timing experiments |

All algorithms are implemented **manually**. NetworkX is used only to store the graph and draw it.
""")
    st.subheader("Complexity Summary")
    rows = [{"Algorithm": n, "Time": t, "Space": s, "Implementation note": note}
            for n, (t, s, note) in COMPLEXITY.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Tech stack: Python · Streamlit · NetworkX · Matplotlib · Pandas · NumPy · Jupyter Notebook")


PAGES = {
    "🏙️ Road Network": page_network,
    "🛣️ Route Planning": page_route,
    "🚦 Traffic Analysis": page_traffic,
    "🔍 Network Connectivity": page_connectivity,
    "🏗️ Infrastructure Planning": page_mst,
    "📊 Algorithm Comparison": page_compare,
    "ℹ️ About Project": page_about,
}


def main() -> None:
    init_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("<div class='hero'><h1>🚦 Smart City Traffic Management System</h1>"
                "<p>Graph-Based Route Optimization and Traffic Analysis</p></div>", unsafe_allow_html=True)

    show_flash()
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", list(PAGES), key="page", label_visibility="collapsed")
    graph = st.session_state.graph
    st.sidebar.divider()
    st.sidebar.caption(f"Current network: {graph.number_of_nodes()} intersections, "
                       f"{graph.number_of_edges()} roads")
    PAGES[page]()


main()
