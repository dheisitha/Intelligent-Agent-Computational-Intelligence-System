# README — Assignment 3: Integrated Intelligent System Project

## Files

|File|Description|
|-|-|
|`baseline\_astar.py`|Task 1: A\* baseline with constant 100 km/h speed|
|`fuzzy\_system.py`|Task 2: Fuzzy Inference System (implemented from scratch)|
|`integrated\_system.py`|Task 3: Integrated hybrid A\* + FIS + replanning agent|

## Dependencies

|Package|Version|
|-|-|
|Python|3.10+|
|numpy|**2.0+** (requires `np.trapezoid`, introduced in NumPy 2.0)|
|matplotlib|3.5+|

> No scikit-fuzzy is required. The fuzzy inference system is implemented from scratch using NumPy.

## Installation

**Windows / macOS:**

```
pip install "numpy>=2.0" matplotlib
```

**Linux:**

```
pip3 install "numpy>=2.0" matplotlib
```

If `pip3` is not found on Linux, try:

```
python3 -m pip install "numpy>=2.0" matplotlib
```

To verify your installed versions:

**Windows / macOS:**

```
python -c "import numpy, matplotlib; print(numpy.\_\_version\_\_, matplotlib.\_\_version\_\_)"
```

**Linux:**

```
python3 -c "import numpy, matplotlib; print(numpy.\_\_version\_\_, matplotlib.\_\_version\_\_)"
```

## How to Run

> \*\*Linux users:\*\* replace `python` with `python3` in all commands below.

### Task 1 — Baseline A\* (constant 100 km/h)

```
python baseline\_astar.py
```

Outputs: full A\* search trace (g, h, f per node), resulting path, distance, and travel time.

### Task 2 — Fuzzy Inference System

```
python fuzzy\_system.py
```

Outputs:

* `fig\_membership\_functions.png` — all three membership function plots
* `fig\_rule\_matrix.png`          — 3×3 rule matrix heatmap
* `fig\_defuzzification.png`      — defuzzification output for a representative segment
* Printed speed lookup table for all linguistic label combinations

### Task 3 — Integrated System + Replanning

```
python integrated\_system.py
```

Outputs: initial plans and replanning results for fragility levels low / medium / high, plus a side-by-side comparison table.

## Notes

* Start node: **N1**, Goal node: **N26** (Deakin Waurn Ponds campus road network)
* Task 3 imports from Tasks 1 and 2 — all three files must be in the same directory
* School-zone edges are selected with `random.seed(42)` for full reproducibility across all experiments

