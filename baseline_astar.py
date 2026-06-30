"""
Task 1: Baseline A* Planner with Constant Speed
Deakin Waurn Ponds Campus road network model.
Cost unit: meters (distance). Travel time computed using constant speed of 100 km/h.

Author: Dheisitha Kulunuguna
"""

import heapq
import math
import time

# ---------------------------------------------------------------------------
# Environment model
# ---------------------------------------------------------------------------

# Node coordinates (based on campus map grid overlay, used only for heuristic scaling)
coords = {
    "N1":  (11.5, 3.5),  "N2":  (11.0, 3.5),  "N3":  (7.7,  3.5),
    "N4":  (8.9,  2.5),  "N5":  (11.5, 5.75),  "N6":  (11.5, 6.1),
    "N7":  (10.8, 5.75), "N8":  (10.3, 6.25),  "N9":  (9.5,  5.5),
    "N10": (7.8,  5.5),  "N11": (7.75, 5.8),   "N12": (8.0,  4.25),
    "N13": (5.0,  5.5),  "N14": (3.5,  4.5),   "N15": (8.25, 7.75),
    "N16": (11.75,7.25), "N17": (6.1,  5.5),   "N18": (5.4,  4.5),
    "N19": (6.6,  5.25), "N20": (6.4,  2.6),   "N21": (5.7,  1.6),
    "N22": (4.1,  1.6),  "N23": (3.8,  2.25),  "N24": (1.7,  1.25),
    "N25": (1.25, 0.5),  "N26": (0.8,  1.4)
}

# Undirected graph: adjacency list with distances in meters
graph = {
    "N1":  [("N2", 80),   ("N5", 350)],
    "N2":  [("N1", 80),   ("N3", 500), ("N7", 350), ("N4", 500)],
    "N3":  [("N2", 500),  ("N20", 270), ("N4", 280)],
    "N4":  [("N2", 500),  ("N21", 700), ("N3", 280)],
    "N5":  [("N1", 350),  ("N6", 70),  ("N7", 100), ("N12", 800)],
    "N6":  [("N5", 70),   ("N8", 200), ("N16", 170)],
    "N7":  [("N5", 100),  ("N2", 350), ("N9", 260)],
    "N8":  [("N6", 200),  ("N10", 350)],
    "N9":  [("N7", 260),  ("N10", 350), ("N12", 350)],
    "N10": [("N8", 350),  ("N9", 350), ("N11", 50), ("N12", 200), ("N19", 190)],
    "N11": [("N10", 50)],
    "N12": [("N5", 800),  ("N10", 200), ("N9", 350)],
    "N13": [("N17", 190), ("N14", 270), ("N15", 850)],
    "N14": [("N13", 270), ("N18", 250), ("N22", 750)],
    "N15": [("N13", 850), ("N16", 550)],
    "N16": [("N6", 170),  ("N15", 550)],
    "N17": [("N19", 90),  ("N18", 170), ("N13", 190)],
    "N18": [("N17", 170), ("N14", 250)],
    "N19": [("N10", 190), ("N17", 90),  ("N20", 450)],
    "N20": [("N21", 350), ("N23", 550), ("N3", 270), ("N19", 450)],
    "N21": [("N4", 700),  ("N22", 250), ("N20", 350)],
    "N22": [("N21", 250), ("N23", 110), ("N24", 400), ("N14", 750)],
    "N23": [("N22", 110), ("N20", 550)],
    "N24": [("N22", 400), ("N25", 140), ("N26", 140)],
    "N25": [("N24", 140)],
    "N26": [("N24", 140)]
}

CONSTANT_SPEED_KMH = 100.0       # km/h
SPEED_MS = CONSTANT_SPEED_KMH * (1000 / 3600)   # metres per second


def travel_time_seconds(distance_m: float, speed_ms: float) -> float:
    """Convert distance (m) and speed (m/s) to travel time in seconds."""
    return distance_m / speed_ms


# ---------------------------------------------------------------------------
# Heuristic: scaled Euclidean distance converted to travel time
# ---------------------------------------------------------------------------

def _compute_min_scale() -> float:
    """
    Find the minimum (cost / Euclidean-distance) ratio across all edges.
    Using the minimum guarantees the heuristic never overestimates (admissible).
    """
    ratios = []
    for node, neighbours in graph.items():
        x1, y1 = coords[node]
        for nb, cost in neighbours:
            x2, y2 = coords[nb]
            d = math.hypot(x1 - x2, y1 - y2)
            if d > 0:
                ratios.append(cost / d)
    return min(ratios)


_SCALE = _compute_min_scale()   # meters per coordinate unit (lower bound)


def heuristic_baseline(node: str, goal: str) -> float:
    """
    Admissible heuristic for the constant-speed case.
    h(n) = scaled_euclidean_distance / speed  → time in seconds.
    Because _SCALE is the minimum cost-per-unit ratio, scaled Euclidean distance
    never exceeds the true shortest path distance, so h never overestimates travel time.
    """
    x1, y1 = coords[node]
    x2, y2 = coords[goal]
    dist_m = _SCALE * math.hypot(x1 - x2, y1 - y2)
    return travel_time_seconds(dist_m, SPEED_MS)


# ---------------------------------------------------------------------------
# A* search node
# ---------------------------------------------------------------------------

class SearchNode:
    """Wraps a graph node with A* bookkeeping fields."""
    def __init__(self, name: str, parent=None):
        self.name = name
        self.parent = parent
        self.g = float('inf')   # cost so far (seconds)
        self.h = 0.0            # heuristic estimate (seconds)
        self.f = float('inf')   # f = g + h

    def __lt__(self, other):
        return self.f < other.f


# ---------------------------------------------------------------------------
# A* algorithm
# ---------------------------------------------------------------------------

def a_star_baseline(start: str, goal: str, verbose: bool = True) -> dict:
    """
    A* search using constant-speed travel time as the edge cost.
    Edge cost  = distance_m / SPEED_MS  (seconds)
    Heuristic  = heuristic_baseline(n, goal)

    Returns a result dict with path, cost, distance, and search metadata.
    """
    t0 = time.perf_counter()

    # Build fresh SearchNode objects for every graph node
    nodes = {name: SearchNode(name) for name in graph}
    start_node = nodes[start]
    start_node.g = 0.0
    start_node.h = heuristic_baseline(start, goal)
    start_node.f = start_node.h

    open_list = [start_node]
    closed = set()
    nodes_expanded = 0

    if verbose:
        print(f"\n{'='*65}")
        print(f"  A* Baseline  |  Start: {start}  →  Goal: {goal}")
        print(f"  Constant speed: {CONSTANT_SPEED_KMH} km/h")
        print(f"{'='*65}")
        print(f"{'Step':<5} {'Node':<6} {'g(s)':<10} {'h(s)':<10} {'f(s)':<10}")
        print(f"{'-'*45}")

    while open_list:
        current = heapq.heappop(open_list)

        if current.name in closed:
            continue

        nodes_expanded += 1

        if verbose:
            print(f"{nodes_expanded:<5} {current.name:<6} "
                  f"{current.g:<10.3f} {current.h:<10.3f} {current.f:<10.3f}")

        if current.name == goal:
            # Reconstruct path
            path = []
            node = current
            while node:
                path.append(node.name)
                node = node.parent
            path.reverse()

            # Calculate total distance from path
            total_dist_m = 0.0
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                for nb, cost in graph[u]:
                    if nb == v:
                        total_dist_m += cost
                        break

            elapsed = time.perf_counter() - t0
            result = {
                "path": path,
                "total_time_s": current.g,
                "total_dist_m": total_dist_m,
                "nodes_expanded": nodes_expanded,
                "elapsed_s": elapsed,
            }
            if verbose:
                _print_result(result)
            return result

        closed.add(current.name)

        for nb_name, dist_m in graph[current.name]:
            if nb_name in closed:
                continue
            edge_time = travel_time_seconds(dist_m, SPEED_MS)
            new_g = current.g + edge_time
            nb = nodes[nb_name]
            if new_g < nb.g:
                nb.g = new_g
                nb.h = heuristic_baseline(nb_name, goal)
                nb.f = nb.g + nb.h
                nb.parent = current
                heapq.heappush(open_list, nb)

    print("No path found.")
    return {}


def _print_result(result: dict):
    """Print the A* result summary."""
    path = result["path"]
    print(f"\n{'='*65}")
    print(f"  RESULT")
    print(f"{'='*65}")
    print(f"  Path          : {' → '.join(path)}")
    print(f"  Total distance: {result['total_dist_m']:.0f} m  "
          f"({result['total_dist_m']/1000:.3f} km)")
    print(f"  Total time    : {result['total_time_s']:.3f} s  "
          f"({result['total_time_s']/60:.4f} min)")
    print(f"  Nodes expanded: {result['nodes_expanded']}")
    print(f"  Execution time: {result['elapsed_s']*1000:.3f} ms")
    print(f"{'='*65}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    START, GOAL = "N1", "N26"
    result = a_star_baseline(START, GOAL, verbose=True)
