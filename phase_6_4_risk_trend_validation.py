"""
PHASE 6.4

Risk Trend-Aware Budget Allocation -- Validation Experiment

CONTRIBUTION 5: instead of reacting only to the CURRENT risk value,
the CRB-NSR allocator (optimization/weight_update.py) also tracks how
quickly each risk is CHANGING and anticipates rising danger before it
becomes critical. This is combined with a predictive obstacle-avoidance
gradient (optimization/gradient.py) so that the anticipation actually
changes the arm's motion, not merely a weight that multiplies a
still-zero gradient.

This script runs the IDENTICAL scenario -- a single obstacle closing in
fast on the arm -- twice:

    (A) REACTIVE ONLY    : trend_gain = 0.0  (Phase 6.2 behaviour)
    (B) TREND-AWARE       : trend_gain = 0.6  (Phase 6.4, this project)

...and compares:
    - minimum surface clearance achieved (safety outcome)
    - the timestep at which the controller's "obstacles" risk weight
      first exceeds 0.5 (how early it reacts)
    - the obstacle risk-weight curve over time (visual proof of
      anticipation)

Run:
    python3 phase_6_4_risk_trend_validation.py

Output:
    results/phase_6_4_risk_trend_validation.png
    results/phase_6_4_results.csv
"""

import os
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulation.robot_model import Robot
from simulation.obstacle import MovingObstacle

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
FIGURE_OUT_DIR = Path(__file__).resolve().parent / "outputs" / "figures"
FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_scenario(trend_gain, total_steps=90, dt=0.05):
    """
    Run a single fast-approaching-obstacle scenario with the given
    trend_gain (0.0 = purely reactive Phase 6.2 behaviour), and return
    a dict of full time-series diagnostics.
    """

    robot = Robot()
    robot.risk_allocator.trend_gain = trend_gain

    start = np.array(robot.get_end_effector(), dtype=float)

    obstacle = MovingObstacle(
        position=start + np.array([1.2, 0.0]),
        velocity=np.array([-0.25, 0.0]),   # fast, deliberately hard to react to late
        radius=0.12,
        safe_distance=0.45,
        prediction_horizon=2.0,
    )

    desired_velocity = np.array([0.0, 0.02])

    history = {
        "t": [],
        "surface_distance": [],
        "combined_risk": [],
        "obstacle_weight": [],
        "singularity_weight": [],
        "joint_limit_weight": [],
    }

    for step in range(total_steps):

        ee_pos = np.array(robot.get_end_effector(), dtype=float)
        ee_vel = np.array(robot.get_end_effector_velocity(), dtype=float)

        surface_distance = (
            np.linalg.norm(ee_pos - obstacle.position) - obstacle.radius
        )

        joint_velocity = robot.compute_adaptive_joint_velocity(
            desired_velocity, obstacle, dt=dt
        )
        robot.update(joint_velocity, dt=dt)
        obstacle.update(dt=dt)

        diagnostics = robot.risk_allocator.get_diagnostics()

        history["t"].append(step * dt)
        history["surface_distance"].append(surface_distance)
        history["combined_risk"].append(diagnostics["raw_risks"]["obstacles"])
        history["obstacle_weight"].append(diagnostics["weights"]["obstacles"])
        history["singularity_weight"].append(diagnostics["weights"]["singularity"])
        history["joint_limit_weight"].append(diagnostics["weights"]["joint_limits"])

    for key in history:
        history[key] = np.array(history[key])

    return history


def first_crossing_step(weight_history, threshold=0.5):
    above = np.where(weight_history > threshold)[0]
    return int(above[0]) if len(above) > 0 else None


def main():

    print()
    print("=" * 90)
    print("PHASE 6.4 - RISK TREND-AWARE BUDGET ALLOCATION VALIDATION")
    print("=" * 90)
    print()

    reactive = run_scenario(trend_gain=0.0)
    trend_aware = run_scenario(trend_gain=0.6)

    min_dist_reactive = reactive["surface_distance"].min()
    min_dist_trend = trend_aware["surface_distance"].min()

    step_reactive = first_crossing_step(reactive["obstacle_weight"])
    step_trend = first_crossing_step(trend_aware["obstacle_weight"])

    print(f"{'Metric':45s}{'Reactive (6.2)':>18s}{'Trend-Aware (6.4)':>20s}")
    print(f"{'Minimum surface clearance (m)':45s}"
          f"{min_dist_reactive:18.4f}{min_dist_trend:20.4f}")
    print(f"{'Step obstacle weight first > 0.5':45s}"
          f"{str(step_reactive):>18s}{str(step_trend):>20s}")

    improvement = min_dist_trend - min_dist_reactive
    print()
    print(f"RESULT: trend-aware allocation changes minimum clearance by "
          f"{improvement:+.4f} m versus purely reactive allocation.")
    if step_trend is not None and step_reactive is not None:
        print(f"RESULT: trend-aware allocation crosses 50% obstacle-priority "
              f"{step_reactive - step_trend} steps "
              f"({(step_reactive - step_trend) * 0.05:.2f} s) earlier.")
    elif step_trend is not None and step_reactive is None:
        print("RESULT: trend-aware allocation reached >50% obstacle priority; "
              "the purely reactive controller never did within this run.")

    # ------------------------------------------------------------
    # SAVE RESULTS CSV
    # ------------------------------------------------------------
    csv_path = os.path.join(OUT_DIR, "phase_6_4_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "step", "t",
            "reactive_surface_distance", "trend_aware_surface_distance",
            "reactive_obstacle_weight", "trend_aware_obstacle_weight",
        ])
        for i in range(len(reactive["t"])):
            writer.writerow([
                i, reactive["t"][i],
                reactive["surface_distance"][i], trend_aware["surface_distance"][i],
                reactive["obstacle_weight"][i], trend_aware["obstacle_weight"][i],
            ])
    print(f"\nResults CSV saved to {csv_path}")

    # ------------------------------------------------------------
    # PLOTS
    # ------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(reactive["t"], reactive["obstacle_weight"],
                 color="crimson", label="Reactive only (trend_gain=0.0)")
    axes[0].plot(trend_aware["t"], trend_aware["obstacle_weight"],
                 color="royalblue", label="Trend-aware (trend_gain=0.6)")
    axes[0].axhline(0.5, color="black", ls="--", lw=1, label="50% priority threshold")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Obstacle-avoidance risk weight")
    axes[0].set_title("How Early Does the Controller Prioritize Avoidance?")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(reactive["t"], reactive["surface_distance"],
                 color="crimson", label="Reactive only")
    axes[1].plot(trend_aware["t"], trend_aware["surface_distance"],
                 color="royalblue", label="Trend-aware")
    axes[1].axhline(0, color="black", lw=1, ls="--", label="Obstacle surface")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("End-effector clearance from obstacle (m)")
    axes[1].set_title("Resulting Safety Margin")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.suptitle("Phase 6.4: Risk Trend-Aware Budget Allocation vs. Purely Reactive",
                 fontsize=13)
    fig.tight_layout()

    fig_path = os.path.join(OUT_DIR, "phase_6_4_risk_trend_validation.png")
    fig.savefig(fig_path, dpi=150)

    shared_fig_path = FIGURE_OUT_DIR / "phase_6_4_risk_trend_validation.png"
    fig.savefig(shared_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Plot saved to {fig_path}")
    print(f"Plot also saved to {shared_fig_path}")
    print()
    print("=" * 90)
    print("PHASE 6.4 COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()
