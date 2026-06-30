"""
Task 2: Fuzzy Inference System for Maximum Safe Speed
Inputs : fragility  (0-10 scale)
         bumpiness  (0-10 scale)
Output : max_safe_speed (40-100 km/h)

Membership functions: triangular / trapezoidal, defined manually.
Inference  : Mamdani (min for AND, max for aggregation).
Defuzz     : Centroid of area.

Author: Dheisitha Kulunuguna
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ---------------------------------------------------------------------------
# Universe of discourse
# ---------------------------------------------------------------------------

FRAG_RANGE  = np.linspace(0, 10, 1000)   # fragility
BUMP_RANGE  = np.linspace(0, 10, 1000)   # bumpiness
SPEED_RANGE = np.linspace(40, 100, 1000) # max safe speed (km/h)


# ---------------------------------------------------------------------------
# Membership function helpers
# ---------------------------------------------------------------------------

def trimf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Triangular membership function with peak at b."""
    y = np.zeros_like(x, dtype=float)
    # Rising slope
    mask = (x >= a) & (x < b)
    y[mask] = (x[mask] - a) / (b - a)
    # Falling slope
    mask = (x >= b) & (x <= c)
    y[mask] = (c - x[mask]) / (c - b)
    return y


def trapmf(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Trapezoidal membership function: rises a→b, flat b→c, falls c→d."""
    y = np.zeros_like(x, dtype=float)
    if b > a:
        mask = (x >= a) & (x < b)
        y[mask] = (x[mask] - a) / (b - a)
    mask = (x >= b) & (x <= c)
    y[mask] = 1.0
    if d > c:
        mask = (x > c) & (x <= d)
        y[mask] = (d - x[mask]) / (d - c)
    return y


# ---------------------------------------------------------------------------
# Fuzzy variables
# ---------------------------------------------------------------------------

# --- Fragility ---
def fragility_low(x):    return trapmf(x, 0, 0, 2.5, 5.0)
def fragility_medium(x): return trimf(x, 2.5, 5.0, 7.5)
def fragility_high(x):   return trapmf(x, 5.0, 7.5, 10, 10)

# --- Bumpiness ---
def bumpiness_low(x):    return trapmf(x, 0, 0, 2.5, 5.0)
def bumpiness_medium(x): return trimf(x, 2.5, 5.0, 7.5)
def bumpiness_high(x):   return trapmf(x, 5.0, 7.5, 10, 10)

# --- Max Safe Speed ---
def speed_low(x):    return trapmf(x, 40, 40, 55, 70)    # ~40–55 km/h
def speed_medium(x): return trimf(x, 55, 70, 85)         # ~70 km/h
def speed_high(x):   return trapmf(x, 70, 85, 100, 100)  # ~85–100 km/h


# ---------------------------------------------------------------------------
# Rule base  (9 rules covering all input combinations)
# Format: (fragility_label, bumpiness_label) → speed_label
# ---------------------------------------------------------------------------

RULES = [
    # LOW fragility
    ("low",    "low",    "high"),
    ("low",    "medium", "high"),
    ("low",    "high",   "medium"),
    # MEDIUM fragility
    ("medium", "low",    "high"),
    ("medium", "medium", "medium"),
    ("medium", "high",   "low"),
    # HIGH fragility
    ("high",   "low",    "medium"),
    ("high",   "medium", "low"),
    ("high",   "high",   "low"),
]

_FRAG_MF  = {"low": fragility_low,  "medium": fragility_medium,  "high": fragility_high}
_BUMP_MF  = {"low": bumpiness_low,  "medium": bumpiness_medium,  "high": bumpiness_high}
_SPEED_MF = {"low": speed_low,      "medium": speed_medium,      "high": speed_high}


# ---------------------------------------------------------------------------
# Fuzzy inference
# ---------------------------------------------------------------------------

def fuzzify(value: float, mf_dict: dict) -> dict:
    """Return membership degrees for a crisp input across all MFs."""
    point = np.array([value])
    return {label: float(mf(point)[0]) for label, mf in mf_dict.items()}


def infer(fragility_val: float, bumpiness_val: float) -> float:
    """
    Full Mamdani inference pipeline:
      1. Fuzzification
      2. Rule evaluation (AND = min)
      3. Implication (clip output MF at rule strength)
      4. Aggregation (max across rules)
      5. Defuzzification (COG method)

    Returns crisp safe speed in km/h, clamped to [40, 100].
    """
    # 1. Fuzzify inputs
    frag_deg = fuzzify(fragility_val, _FRAG_MF)
    bump_deg = fuzzify(bumpiness_val, _BUMP_MF)

    # 2 & 3. Evaluate rules → aggregate clipped output MFs
    aggregated = np.zeros_like(SPEED_RANGE)

    for frag_lbl, bump_lbl, speed_lbl in RULES:
        strength = min(frag_deg[frag_lbl], bump_deg[bump_lbl])
        if strength == 0:
            continue
        clipped = np.minimum(strength, _SPEED_MF[speed_lbl](SPEED_RANGE))
        aggregated = np.maximum(aggregated, clipped)   # 4. Aggregate

    # 5. Defuzzify: centroid
    total_area = np.trapezoid(aggregated, SPEED_RANGE)
    if total_area == 0:
        return 70.0   # fallback to medium speed
    centroid = np.trapezoid(aggregated * SPEED_RANGE, SPEED_RANGE) / total_area
    return float(np.clip(centroid, 40, 100))


# ---------------------------------------------------------------------------
# Linguistic label mapping (for integration with Task 3)
# ---------------------------------------------------------------------------

# Maps linguistic bumpiness labels used in the graph to numeric values
BUMPINESS_LABELS = {
    "smooth":   1.5,
    "moderate": 5.0,
    "rough":    8.5,
}

FRAGILITY_LABELS = {
    "low":    1.5,
    "medium": 5.0,
    "high":   8.5,
}


def label_to_speed(bumpiness_label: str, fragility_label: str) -> float:
    """Convert linguistic labels to a crisp safe speed via fuzzy inference."""
    bv = BUMPINESS_LABELS.get(bumpiness_label, 5.0)
    fv = FRAGILITY_LABELS.get(fragility_label, 5.0)
    return infer(fv, bv)


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------

def plot_membership_functions(save_path: str = None):
    """Plot all three sets of membership functions in one figure."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Fragility
    ax = axes[0]
    ax.plot(FRAG_RANGE, fragility_low(FRAG_RANGE),    'b-',  label='Low')
    ax.plot(FRAG_RANGE, fragility_medium(FRAG_RANGE), 'g--', label='Medium')
    ax.plot(FRAG_RANGE, fragility_high(FRAG_RANGE),   'r-',  label='High')
    ax.set_title('Fragility', fontweight='bold')
    ax.set_xlabel('Fragility level (0–10)')
    ax.set_ylabel('Membership degree')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(-0.05, 1.15)

    # Bumpiness
    ax = axes[1]
    ax.plot(BUMP_RANGE, bumpiness_low(BUMP_RANGE),    'b-',  label='Low')
    ax.plot(BUMP_RANGE, bumpiness_medium(BUMP_RANGE), 'g--', label='Medium')
    ax.plot(BUMP_RANGE, bumpiness_high(BUMP_RANGE),   'r-',  label='High')
    ax.set_title('Bumpiness', fontweight='bold')
    ax.set_xlabel('Bumpiness level (0–10)')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(-0.05, 1.15)

    # Speed
    ax = axes[2]
    ax.plot(SPEED_RANGE, speed_low(SPEED_RANGE),    'b-',  label='Low (~40–55)')
    ax.plot(SPEED_RANGE, speed_medium(SPEED_RANGE), 'g--', label='Medium (~70)')
    ax.plot(SPEED_RANGE, speed_high(SPEED_RANGE),   'r-',  label='High (~85–100)')
    ax.set_title('Max Safe Speed', fontweight='bold')
    ax.set_xlabel('Speed (km/h)')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(-0.05, 1.15)

    plt.suptitle('Fuzzy Membership Functions', fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def plot_defuzzification(fragility_val: float, bumpiness_val: float,
                         save_path: str = None):
    """
    Show the aggregated output MF and centroid for one representative segment.
    """
    frag_deg = fuzzify(fragility_val, _FRAG_MF)
    bump_deg = fuzzify(bumpiness_val, _BUMP_MF)

    aggregated = np.zeros_like(SPEED_RANGE)
    rule_info = []

    for frag_lbl, bump_lbl, speed_lbl in RULES:
        strength = min(frag_deg[frag_lbl], bump_deg[bump_lbl])
        if strength == 0:
            continue
        clipped = np.minimum(strength, _SPEED_MF[speed_lbl](SPEED_RANGE))
        aggregated = np.maximum(aggregated, clipped)
        rule_info.append((frag_lbl, bump_lbl, speed_lbl, round(strength, 3)))

    total_area = np.trapezoid(aggregated, SPEED_RANGE)
    centroid = (np.trapezoid(aggregated * SPEED_RANGE, SPEED_RANGE) / total_area
                if total_area > 0 else 70.0)
    centroid = float(np.clip(centroid, 40, 100))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(SPEED_RANGE, aggregated, alpha=0.35, color='steelblue',
                    label='Aggregated output MF')
    ax.plot(SPEED_RANGE, aggregated, 'steelblue', linewidth=1.5)
    ax.axvline(centroid, color='red', linewidth=2,
               label=f'Centroid = {centroid:.1f} km/h')
    ax.set_xlabel('Max Safe Speed (km/h)')
    ax.set_ylabel('Membership degree')
    ax.set_title(
        f'Defuzzification Output\n'
        f'Fragility={fragility_val} (bumpiness={bumpiness_val})',
        fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Annotate active rules
    rule_text = "\n".join(
        [f"IF frag={r[0]} AND bump={r[1]} THEN speed={r[2]}  [α={r[3]}]"
         for r in rule_info])
    ax.text(0.02, 0.97, rule_text, transform=ax.transAxes,
            fontsize=7.5, va='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return centroid


def plot_rule_matrix(save_path: str = None):
    """3x3 rule matrix heatmap: rows=fragility, cols=bumpiness, cell=speed."""
    labels = ["Low", "Medium", "High"]
    # speed encoded: high=3, medium=2, low=1
    speed_num = {"high": 3, "medium": 2, "low": 1}
    speed_label = {3: "High\n(≥85)", 2: "Medium\n(~70)", 1: "Low\n(≤55)"}
    colors = {3: "#4caf50", 2: "#ff9800", 1: "#f44336"}

    matrix = np.zeros((3, 3), dtype=int)
    for fi, fl in enumerate(["low", "medium", "high"]):
        for bi, bl in enumerate(["low", "medium", "high"]):
            for r in RULES:
                if r[0] == fl and r[1] == bl:
                    matrix[fi, bi] = speed_num[r[2]]

    fig, ax = plt.subplots(figsize=(6, 5))
    for i in range(3):
        for j in range(3):
            val = matrix[i, j]
            ax.add_patch(plt.Rectangle((j, 2 - i), 1, 1,
                                       color=colors[val], alpha=0.75))
            ax.text(j + 0.5, 2 - i + 0.5, speed_label[val],
                    ha='center', va='center', fontsize=10, fontweight='bold')

    ax.set_xlim(0, 3); ax.set_ylim(0, 3)
    ax.set_xticks([0.5, 1.5, 2.5]); ax.set_xticklabels(labels)
    ax.set_yticks([0.5, 1.5, 2.5]); ax.set_yticklabels(labels[::-1])
    ax.set_xlabel('Bumpiness', fontweight='bold')
    ax.set_ylabel('Fragility', fontweight='bold')
    ax.set_title('Fuzzy Rule Matrix\n(Output: Max Safe Speed)', fontweight='bold')

    patches = [mpatches.Patch(color=colors[3], label='High speed'),
               mpatches.Patch(color=colors[2], label='Medium speed'),
               mpatches.Patch(color=colors[1], label='Low speed')]
    ax.legend(handles=patches, loc='upper right', fontsize=9)
    ax.grid(True, color='white', linewidth=2)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Entry point: demonstrate the FIS and generate all plots
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Fuzzy Inference System Demo ===\n")

    plot_membership_functions(save_path="fig_membership_functions.png")
    plot_rule_matrix(save_path="fig_rule_matrix.png")

    # Representative segment: medium fragility, moderate bumpiness
    rep_frag, rep_bump = 5.0, 5.0
    speed = plot_defuzzification(rep_frag, rep_bump,
                                 save_path="fig_defuzzification.png")
    print(f"\nRepresentative segment (fragility={rep_frag}, bumpiness={rep_bump}):")
    print(f"  → Max safe speed = {speed:.2f} km/h")

    # Show speed table across all label combinations
    print("\nFuzzy speed look-up (linguistic labels):")
    print(f"{'Fragility':<10} {'Bumpiness':<12} {'Speed (km/h)':<14}")
    print("-" * 38)
    for fl in ["low", "medium", "high"]:
        for bl in ["smooth", "moderate", "rough"]:
            s = label_to_speed(bl, fl)
            print(f"{fl:<10} {bl:<12} {s:.2f}")
