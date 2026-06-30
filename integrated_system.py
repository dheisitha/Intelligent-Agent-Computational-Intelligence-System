"""
Task 3: Integrated Intelligent System with Replanning
Integrates the fuzzy inference system (Task 2) into the A* planner (Task 1).
Each edge cost is travel time derived from the fuzzy-determined safe speed.
Replanning is triggered after 20% of the route when 60% of segments are
school-zone constrained to 40 km/h.

Author: Dheisitha Kulunuguna
"""

import heapq
import math
import time
import random

from task1_baseline_astar import graph, coords
from task2_fuzzy_system import label_to_speed

# ---------------------------------------------------------------------------
# Road segment properties: bumpiness assigned per edge
# ---------------------------------------------------------------------------

# Bumpiness label for each edge (undirected: stored once, looked up both ways).
# Based on road type inferred from campus layout.
EDGE_BUMPINESS = {
    ("N1",  "N2"):  "smooth",
    ("N2",  "N3"):  "moderate",
    ("N3",  "N4"):  "smooth",
    ("N2",  "N4"):  "moderate",
    ("N1",  "N5"):  "smooth",
    ("N5",  "N6"):  "smooth",
    ("N5",  "N7"):  "smooth",
    ("N5",  "N12"): "rough",
    ("N6",  "N8"):  "moderate",
    ("N6",  "N16"): "smooth",
    ("N7",  "N2"):  "moderate",
    ("N7",  "N9"):  "moderate",
    ("N8",  "N10"): "moderate",
    ("N9",  "N10"): "rough",
    ("N9",  "N12"): "moderate",
    ("N10", "N11"): "smooth",
    ("N10", "N12"): "smooth",
    ("N10", "N19"): "smooth",
    ("N13", "N17"): "smooth",
    ("N13", "N14"): "moderate",
    ("N13", "N15"): "rough",
    ("N14", "N18"): "smooth",
    ("N14", "N22"): "rough",
    ("N15", "N16"): "rough",
    ("N17", "N18"): "smooth",
    ("N17", "N19"): "smooth",
    ("N19", "N20"): "moderate",
    ("N20", "N3"):  "moderate",
    ("N20", "N21"): "smooth",
    ("N20", "N23"): "rough",
    ("N21", "N4"):  "rough",
    ("N21", "N22"): "smooth",
    ("N22", "N23"): "smooth",
    ("N22", "N24"): "moderate",
    ("N24", "N25"): "smooth",
    ("N24", "N26"): "smooth",
}


def get_bumpiness(u: str, v: str) -> str:
    """Return bumpiness label for edge (u,v), undirected lookup."""
    return EDGE_BUMPINESS.get((u, v)) or EDGE_BUMPINESS.get((v, u), "moderate")


# ---------------------------------------------------------------------------
# Speed resolution (with optional school-zone cap)
# ---------------------------------------------------------------------------

SCHOOL_ZONE_SPEED_KMH = 40.0


def edge_speed_kmh(u: str, v: str, fragility_label: str,
                   school_zone_edges: set = None) -> float:
    """
    Return effective travel speed for edge (u,v):
      - If school-zone constrained → 40 km/h
      - Otherwise → fuzzy-inferred safe speed
    """
    edge = tuple(sorted([u, v]))
    if school_zone_edges and edge in school_zone_edges:
        return SCHOOL_ZONE_SPEED_KMH
    bumpiness = get_bumpiness(u, v)
    return label_to_speed(bumpiness, fragility_label)


def edge_time_s(u: str, v: str, dist_m: float, fragility_label: str,
                school_zone_edges: set = None) -> float:
    """Travel time in seconds for one edge."""
    spd_kmh = edge_speed_kmh(u, v, fragility_label, school_zone_edges)
    spd_ms  = spd_kmh * (1000 / 3600)
    return dist_m / spd_ms


# ---------------------------------------------------------------------------
# Heuristic for the integrated (fuzzy-informed) case
# ---------------------------------------------------------------------------

def _compute_max_fuzzy_speed() -> float:
    """Return the maximum possible fuzzy-inferred speed across all MF combinations."""
    # Maximum occurs at low fragility, smooth bumpiness → label_to_speed("smooth","low")
    return label_to_speed("smooth", "low")   # ~88.33 km/h


_MAX_FUZZY_SPEED_MS = _compute_max_fuzzy_speed() * (1000 / 3600)


def heuristic_integrated(node: str, goal: str) -> float:
    """
    Admissible heuristic for the integrated case.
    Uses the same scaled Euclidean distance as Task 1, but divides by the
    maximum possible fuzzy speed instead of the constant speed.
    This guarantees h(n) ≤ true travel time because:
      (a) scaled Euclidean distance ≤ true path distance (lower bound on distance)
      (b) maximum fuzzy speed ≥ actual speed on any segment (upper bound on speed)
    Therefore h(n) = lower_bound_distance / upper_bound_speed ≤ true time.
    """
    x1, y1 = coords[node]
    x2, y2 = coords[goal]
    # Reuse the same scale factor from baseline to compute distance lower bound
    from task1_baseline_astar import _SCALE
    dist_m = _SCALE * math.hypot(x1 - x2, y1 - y2)
    return dist_m / _MAX_FUZZY_SPEED_MS


# ---------------------------------------------------------------------------
# A* search node
# ---------------------------------------------------------------------------

class SearchNode:
    def __init__(self, name: str, parent=None):
        self.name = name
        self.parent = parent
        self.g = float('inf')
        self.h = 0.0
        self.f = float('inf')

    def __lt__(self, other):
        return self.f < other.f


# ---------------------------------------------------------------------------
# Generic A* (works for baseline, integrated, and replanning)
# ---------------------------------------------------------------------------

def a_star(start: str, goal: str, fragility_label: str,
           school_zone_edges: set = None,
           heuristic_fn=None) -> dict:
    """
    A* search.
    Edge cost = travel time (seconds) using fuzzy safe speed (or school-zone cap).
    heuristic_fn defaults to heuristic_integrated.
    """
    if heuristic_fn is None:
        heuristic_fn = heuristic_integrated

    nodes = {name: SearchNode(name) for name in graph}
    s = nodes[start]
    s.g = 0.0
    s.h = heuristic_fn(start, goal)
    s.f = s.h
    open_list = [s]
    closed = set()
    nodes_expanded = 0
    t0 = time.perf_counter()

    while open_list:
        current = heapq.heappop(open_list)
        if current.name in closed:
            continue
        nodes_expanded += 1

        if current.name == goal:
            path = []
            node = current
            while node:
                path.append(node.name)
                node = node.parent
            path.reverse()
            total_dist = _path_distance(path)
            return {
                "path": path,
                "total_time_s": current.g,
                "total_dist_m": total_dist,
                "nodes_expanded": nodes_expanded,
                "elapsed_s": time.perf_counter() - t0,
            }

        closed.add(current.name)

        for nb_name, dist_m in graph[current.name]:
            if nb_name in closed:
                continue
            t = edge_time_s(current.name, nb_name, dist_m,
                            fragility_label, school_zone_edges)
            new_g = current.g + t
            nb = nodes[nb_name]
            if new_g < nb.g:
                nb.g = new_g
                nb.h = heuristic_fn(nb_name, goal)
                nb.f = nb.g + nb.h
                nb.parent = current
                heapq.heappush(open_list, nb)

    return {}


def _path_distance(path: list) -> float:
    """Sum up edge distances (metres) for a node path."""
    total = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        for nb, cost in graph[u]:
            if nb == v:
                total += cost
                break
    return total


def _path_time(path: list, fragility_label: str,
               school_zone_edges: set = None) -> float:
    """Compute actual travel time (seconds) for a node path."""
    total = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        for nb, cost in graph[u]:
            if nb == v:
                total += edge_time_s(u, v, cost, fragility_label, school_zone_edges)
                break
    return total


# ---------------------------------------------------------------------------
# School-zone edge selection (reproducible via fixed seed)
# ---------------------------------------------------------------------------

SCHOOL_ZONE_SEED = 42
SCHOOL_ZONE_FRACTION = 0.60


def select_school_zone_edges(seed: int = SCHOOL_ZONE_SEED,
                             fraction: float = SCHOOL_ZONE_FRACTION) -> set:
    """
    Randomly select 60% of all unique undirected edges as school-zone constrained.
    Uses a fixed random seed for full reproducibility across all experiments.
    Returns a set of canonical (sorted tuple) edge pairs.
    """
    all_edges = set()
    for u, neighbours in graph.items():
        for v, _ in neighbours:
            all_edges.add(tuple(sorted([u, v])))
    all_edges = sorted(all_edges)   # deterministic ordering before shuffle

    rng = random.Random(seed)
    n_school = math.ceil(len(all_edges) * fraction)
    school_edges = set(rng.sample(all_edges, n_school))
    return school_edges


# ---------------------------------------------------------------------------
# Replanning agent (reactive layer)
# ---------------------------------------------------------------------------

class DeliveryAgent:
    """
    Reactive delivery agent that:
      1. Plans an initial route using fuzzy-informed A*.
      2. After 20% of nodes are visited, activates school-zone constraints.
      3. Replans from the current node using the constrained graph.
    """

    def __init__(self, start: str, goal: str, fragility_label: str):
        self.start = start
        self.goal = goal
        self.fragility_label = fragility_label
        self.school_zone_edges = select_school_zone_edges()

    def plan(self, school_zone_edges: set = None) -> dict:
        """Run A* with optional school-zone constraints."""
        return a_star(self.start, self.goal, self.fragility_label,
                      school_zone_edges=school_zone_edges)

    def run(self, verbose: bool = True) -> dict:
        """
        Execute the full agent loop:
          Phase 1: Initial plan (no school zone).
          Phase 2: Replan from the 20%-node checkpoint.
        """
        # ---- Phase 1: Initial plan ----
        initial_result = self.plan(school_zone_edges=None)
        initial_path = initial_result["path"]

        # Determine replan trigger: 20% of nodes, rounded up
        n_total = len(initial_path)
        n_visited = math.ceil(0.20 * n_total)
        replan_node = initial_path[n_visited - 1]   # node at 20% mark

        # Segment of path already travelled
        travelled_prefix = initial_path[:n_visited]

        if verbose:
            print(f"\n{'='*65}")
            print(f"  INITIAL PLAN  |  Fragility: {self.fragility_label}")
            print(f"{'='*65}")
            print(f"  Path          : {' → '.join(initial_path)}")
            print(f"  Total nodes   : {n_total}")
            print(f"  Replan after  : {n_visited} node(s)  (replan node: {replan_node})")
            print(f"  Total dist    : {initial_result['total_dist_m']:.0f} m")
            print(f"  Total time    : {initial_result['total_time_s']:.3f} s "
                  f"({initial_result['total_time_s']/60:.3f} min)")

        # ---- Phase 2: Replan from replan_node with school-zone active ----
        # Save original start, temporarily replan from replan_node
        orig_start = self.start
        self.start = replan_node
        replan_result = self.plan(school_zone_edges=self.school_zone_edges)
        self.start = orig_start

        replan_path = replan_result["path"]

        # Full actual path = prefix already travelled + replanned suffix
        actual_path = travelled_prefix[:-1] + replan_path  # avoid duplicate replan_node

        # Compute actual travel time: prefix uses no school zone, suffix uses school zone
        prefix_time = _path_time(travelled_prefix, self.fragility_label,
                                 school_zone_edges=None)
        suffix_time = _path_time(replan_path, self.fragility_label,
                                 school_zone_edges=self.school_zone_edges)
        actual_time = prefix_time + suffix_time
        actual_dist = _path_distance(actual_path)

        if verbose:
            print(f"\n{'='*65}")
            print(f"  AFTER REPLANNING  |  Fragility: {self.fragility_label}")
            print(f"{'='*65}")
            school_count = len(self.school_zone_edges)
            total_edges = sum(len(v) for v in graph.values()) // 2
            print(f"  School-zone edges : {school_count}/{total_edges} "
                  f"({school_count/total_edges*100:.0f}%)")
            print(f"  Replanned from    : {replan_node}")
            print(f"  Replanned suffix  : {' → '.join(replan_path)}")
            print(f"  Actual full path  : {' → '.join(actual_path)}")
            print(f"  Actual dist       : {actual_dist:.0f} m")
            print(f"  Actual time       : {actual_time:.3f} s "
                  f"({actual_time/60:.3f} min)")
            print(f"  Time increase     : "
                  f"{actual_time - initial_result['total_time_s']:+.3f} s")

        return {
            "fragility":          self.fragility_label,
            "initial_path":       initial_path,
            "initial_dist_m":     initial_result["total_dist_m"],
            "initial_time_s":     initial_result["total_time_s"],
            "replan_node":        replan_node,
            "n_visited":          n_visited,
            "replanned_path":     replan_path,
            "actual_path":        actual_path,
            "actual_dist_m":      actual_dist,
            "actual_time_s":      actual_time,
            "delta_time_s":       actual_time - initial_result["total_time_s"],
            "school_zone_edges":  self.school_zone_edges,
        }


# ---------------------------------------------------------------------------
# Comparison: integrated vs baseline for multiple fragility levels
# ---------------------------------------------------------------------------

def run_all_fragility_levels(start: str, goal: str,
                             fragility_levels: list = None) -> list:
    """
    Run the full integrated agent loop for each fragility level.
    Returns a list of result dicts.
    """
    if fragility_levels is None:
        fragility_levels = ["low", "medium", "high"]

    results = []
    for fl in fragility_levels:
        print(f"\n{'#'*65}")
        print(f"  FRAGILITY LEVEL: {fl.upper()}")
        print(f"{'#'*65}")
        agent = DeliveryAgent(start, goal, fl)
        result = agent.run(verbose=True)
        results.append(result)
    return results


def print_comparison_table(baseline_result: dict, integrated_results: list):
    """Print a side-by-side comparison table."""
    print(f"\n{'='*75}")
    print(f"  COMPARISON TABLE: Baseline vs Integrated (initial plan)")
    print(f"{'='*75}")
    print(f"{'Scenario':<28} {'Path':<35} {'Dist(m)':<10} {'Time(s)':<10}")
    print(f"{'-'*75}")

    bp = baseline_result
    print(f"{'Baseline (100 km/h)':<28} "
          f"{' → '.join(bp['path']):<35} "
          f"{bp['total_dist_m']:<10.0f} "
          f"{bp['total_time_s']:<10.3f}")

    for r in integrated_results:
        label = f"Integrated frag={r['fragility']}"
        print(f"{label:<28} "
              f"{' → '.join(r['initial_path']):<35} "
              f"{r['initial_dist_m']:<10.0f} "
              f"{r['initial_time_s']:<10.3f}")

    print(f"\n{'='*75}")
    print(f"  REPLANNING RESULTS")
    print(f"{'='*75}")
    print(f"{'Fragility':<10} {'Before(s)':<12} {'After(s)':<12} "
          f"{'Δ Time(s)':<12} {'Route change?'}")
    print(f"{'-'*60}")
    for r in integrated_results:
        route_changed = r["initial_path"] != r["actual_path"]
        print(f"{r['fragility']:<10} "
              f"{r['initial_time_s']:<12.3f} "
              f"{r['actual_time_s']:<12.3f} "
              f"{r['delta_time_s']:<+12.3f} "
              f"{'Yes' if route_changed else 'No'}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    START, GOAL = "N1", "N26"

    # Run baseline for comparison
    from task1_baseline_astar import a_star_baseline
    print("Running baseline A* ...")
    baseline = a_star_baseline(START, GOAL, verbose=False)
    print(f"Baseline path: {' → '.join(baseline['path'])}")
    print(f"Baseline time: {baseline['total_time_s']:.3f} s")

    # Run integrated system for all fragility levels
    integrated_results = run_all_fragility_levels(START, GOAL)

    # Print comparison
    print_comparison_table(baseline, integrated_results)
