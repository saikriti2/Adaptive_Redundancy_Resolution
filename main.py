"""
PHASE 6.1

Relative-Motion Predictive Collision Experiment

This experiment records:

1. Adaptive risk allocation
2. Minimum singular value
3. Adaptive damping
4. Obstacle distance
5. Predicted closest distance
6. Combined obstacle risk
7. Robot trajectory
8. Moving obstacle trajectory

Then it generates four research plots.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulation.robot_model import Robot
from simulation.obstacle import MovingObstacle


def save_figure(fig, filename):
    output_dir = Path(__file__).resolve().parent / "outputs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / filename
    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Saved figure: {output_path}")


def main():

    # ============================================================
    # INITIALIZE ROBOT
    # ============================================================

    robot = Robot()

    robot_position = np.array(
        robot.get_end_effector(),
        dtype=float
    )

    print()
    print("=" * 80)
    print("PHASE 6.1 - RELATIVE-MOTION COLLISION PREDICTION")
    print("=" * 80)
    print()

    print("Initial Robot Position:")
    print(robot_position)

    # ============================================================
    # INITIALIZE MOVING OBSTACLE
    # ============================================================

    obstacle_start = (
        robot_position
        +
        np.array([0.55, 0.0])
    )

    obstacle_velocity = np.array(
        [-0.08, 0.0],
        dtype=float
    )

    obstacle = MovingObstacle(

        position=obstacle_start,

        velocity=obstacle_velocity,

        radius=0.12,

        safe_distance=0.45,

        prediction_horizon=2.0

    )

    print()
    print("Initial Obstacle Position:")
    print(obstacle.position)

    print()
    print("Initial Center Distance:")
    print(
        np.linalg.norm(
            obstacle.position - robot_position
        )
    )

    # ============================================================
    # DATA STORAGE
    # ============================================================

    steps = []

    singularity_allocations = []
    joint_limit_allocations = []
    obstacle_allocations = []

    singularity_risks = []
    joint_limit_risks = []
    obstacle_risks = []

    amplified_singularity_risks = []
    amplified_joint_limit_risks = []
    amplified_obstacle_risks = []

    minimum_singular_values = []
    adaptive_damping_values = []

    surface_distances = []
    center_distances = []

    predicted_closest_distances = []
    combined_obstacle_risks = []

    robot_trajectory = []
    obstacle_trajectory = []

    robot_velocities = []

    # ============================================================
    # SIMULATION
    # ============================================================

    total_steps = 50

    dt = 0.05

    for step in range(total_steps):

        # --------------------------------------------------------
        # CURRENT ROBOT POSITION
        # --------------------------------------------------------

        current_robot_position = np.array(

            robot.get_end_effector(),

            dtype=float

        )

        # --------------------------------------------------------
        # CURRENT ROBOT VELOCITY
        # --------------------------------------------------------

        robot_velocity = np.array(

            robot.get_end_effector_velocity(),

            dtype=float

        )

        # --------------------------------------------------------
        # OBSTACLE RISK
        # --------------------------------------------------------

        risk = obstacle.compute_risk(

            current_robot_position,

            robot_velocity

        )

        # --------------------------------------------------------
        # DESIRED TASK MOTION
        # --------------------------------------------------------

        desired_velocity = np.array(

            [0.0, 0.01],

            dtype=float

        )

        # --------------------------------------------------------
        # CRB-NSR ADAPTIVE CONTROLLER
        # --------------------------------------------------------

        joint_velocity = (

            robot.compute_adaptive_joint_velocity(

                desired_velocity,

                obstacle

            )

        )

        # --------------------------------------------------------
        # UPDATE ROBOT
        # --------------------------------------------------------

        robot.update(

            joint_velocity,

            dt=dt

        )

        # --------------------------------------------------------
        # UPDATE MOVING OBSTACLE
        # --------------------------------------------------------

        obstacle.update(

            dt=dt

        )

        # --------------------------------------------------------
        # NEW ROBOT POSITION
        # --------------------------------------------------------

        new_robot_position = np.array(

            robot.get_end_effector(),

            dtype=float

        )

        # --------------------------------------------------------
        # DISTANCE MEASUREMENTS
        # --------------------------------------------------------

        center_distance = np.linalg.norm(

            obstacle.position
            -
            new_robot_position

        )

        surface_distance = max(

            center_distance
            -
            obstacle.radius,

            0.0

        )

        # --------------------------------------------------------
        # PREDICTIVE COLLISION VALUES
        # --------------------------------------------------------

        time_of_closest_approach = (

            obstacle.time_of_closest_approach(

                new_robot_position,

                robot_velocity

            )

        )

        predicted_closest_distance = (

            obstacle.predicted_closest_distance(

                new_robot_position,

                robot_velocity

            )

        )

        # ========================================================
        # STORE DATA
        # ========================================================

        steps.append(step + 1)

        # Risk allocation

        singularity_allocations.append(

            robot.last_risk_weights["singularity"]

        )

        joint_limit_allocations.append(

            robot.last_risk_weights["joint_limits"]

        )

        obstacle_allocations.append(

            robot.last_risk_weights["obstacles"]

        )

        # Raw risks

        singularity_risks.append(

            robot.risk_allocator.last_raw_risks["singularity"]

        )

        joint_limit_risks.append(

            robot.risk_allocator.last_raw_risks["joint_limits"]

        )

        obstacle_risks.append(

            robot.risk_allocator.last_raw_risks["obstacles"]

        )

        # Amplified risks

        amplified_singularity_risks.append(

            robot.risk_allocator.last_amplified_risks["singularity"]

        )

        amplified_joint_limit_risks.append(

            robot.risk_allocator.last_amplified_risks["joint_limits"]

        )

        amplified_obstacle_risks.append(

            robot.risk_allocator.last_amplified_risks["obstacles"]

        )

        # Singularity information

        minimum_singular_values.append(

            robot.get_minimum_singular_value()

        )

        adaptive_damping_values.append(

            robot.last_damping

        )

        # Obstacle information

        surface_distances.append(

            surface_distance

        )

        center_distances.append(

            center_distance

        )

        predicted_closest_distances.append(

            predicted_closest_distance

        )

        combined_obstacle_risks.append(

            risk["combined"]

        )

        # Trajectories

        robot_trajectory.append(

            new_robot_position.copy()

        )

        obstacle_trajectory.append(

            obstacle.position.copy()

        )

        robot_velocities.append(

            robot_velocity.copy()

        )

        # ========================================================
        # TERMINAL OUTPUT
        # ========================================================

        print()
        print("-" * 80)

        print("Step:", step + 1)

        print()

        print(

            "Robot Position:",

            new_robot_position

        )

        print(

            "Obstacle Position:",

            obstacle.position

        )

        print()

        print(

            "Surface Distance:",

            surface_distance

        )

        print(

            "Time of Closest Approach:",

            time_of_closest_approach

        )

        print(

            "Predicted Closest Distance:",

            predicted_closest_distance

        )

        print()

        print(

            "Distance Risk:",

            risk["distance"]

        )

        print(

            "Closing Velocity Risk:",

            risk["closing_velocity"]

        )

        print(

            "Prediction Risk:",

            risk["prediction"]

        )

        print(

            "Time-to-Collision Risk:",

            risk["time_to_collision"]

        )

        print()

        print(

            "Combined Obstacle Risk:",

            risk["combined"]

        )

        print()

        print(

            "Risk Allocation:",

            robot.last_risk_weights

        )

        print()

        print(

            "Raw Risks:",

            robot.risk_allocator.last_raw_risks

        )

        print()

        print(

            "Amplified Risks:",

            robot.risk_allocator.last_amplified_risks

        )

        print()

        print(

            "Minimum Singular Value:",

            robot.get_minimum_singular_value()

        )

        print(

            "Adaptive Damping:",

            robot.last_damping

        )

    # ============================================================
    # CONVERT DATA TO NUMPY ARRAYS
    # ============================================================

    steps = np.array(steps)

    robot_trajectory = np.array(robot_trajectory)

    obstacle_trajectory = np.array(obstacle_trajectory)

    # ============================================================
    # FIGURE 1
    # ADAPTIVE RISK ALLOCATION
    # ============================================================

    plt.figure(figsize=(12, 7))

    plt.plot(

        steps,

        singularity_allocations,

        label="Singularity Allocation",

        linewidth=2

    )

    plt.plot(

        steps,

        joint_limit_allocations,

        label="Joint-Limit Allocation",

        linewidth=2

    )

    plt.plot(

        steps,

        obstacle_allocations,

        label="Obstacle Allocation",

        linewidth=2

    )

    plt.xlabel("Simulation Step")

    plt.ylabel("Risk Allocation")

    plt.title(

        "Adaptive Risk Allocation Over Time"

    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    save_figure(plt.gcf(), "adaptive_risk_allocation.png")
    plt.show()

    # ============================================================
    # FIGURE 2
    # SINGULARITY AND ADAPTIVE DAMPING
    # ============================================================

    fig, ax1 = plt.subplots(

        figsize=(12, 7)

    )

    ax1.plot(

        steps,

        minimum_singular_values,

        label="Minimum Singular Value",

        linewidth=2

    )

    ax1.set_xlabel(

        "Simulation Step"

    )

    ax1.set_ylabel(

        "Minimum Singular Value"

    )

    ax1.grid(True)

    ax2 = ax1.twinx()

    ax2.plot(

        steps,

        adaptive_damping_values,

        label="Adaptive Damping",

        linewidth=2

    )

    ax2.set_ylabel(

        "Adaptive Damping"

    )

    plt.title(

        "Singularity Condition and Adaptive Damping"

    )

    fig.tight_layout()

    save_figure(fig, "singularity_and_damping.png")
    plt.show()

    # ============================================================
    # FIGURE 3
    # OBSTACLE DISTANCE AND PREDICTED DISTANCE
    # ============================================================

    plt.figure(figsize=(12, 7))

    plt.plot(

        steps,

        surface_distances,

        label="Current Surface Distance",

        linewidth=2

    )

    plt.plot(

        steps,

        predicted_closest_distances,

        label="Predicted Closest Distance",

        linewidth=2

    )

    plt.axhline(

        y=obstacle.safe_distance,

        linestyle="--",

        label="Safe Distance"

    )

    plt.xlabel(

        "Simulation Step"

    )

    plt.ylabel(

        "Distance"

    )

    plt.title(

        "Current and Predicted Robot-Obstacle Distance"

    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    save_figure(plt.gcf(), "distance_comparison.png")
    plt.show()

    # ============================================================
    # FIGURE 4
    # ROBOT-OBSTACLE RELATIVE TRAJECTORY
    # ============================================================

    plt.figure(figsize=(10, 8))

    # Robot trajectory

    plt.plot(

        robot_trajectory[:, 0],

        robot_trajectory[:, 1],

        label="Robot Trajectory",

        linewidth=2

    )

    # Obstacle trajectory

    plt.plot(

        obstacle_trajectory[:, 0],

        obstacle_trajectory[:, 1],

        label="Obstacle Trajectory",

        linewidth=2

    )

    # Initial robot position

    plt.scatter(

        robot_trajectory[0, 0],

        robot_trajectory[0, 1],

        marker="o",

        s=100,

        label="Initial Robot Position"

    )

    # Final robot position

    plt.scatter(

        robot_trajectory[-1, 0],

        robot_trajectory[-1, 1],

        marker="x",

        s=100,

        label="Final Robot Position"

    )

    # Initial obstacle position

    plt.scatter(

        obstacle_trajectory[0, 0],

        obstacle_trajectory[0, 1],

        marker="o",

        s=100,

        label="Initial Obstacle Position"

    )

    # Final obstacle position

    plt.scatter(

        obstacle_trajectory[-1, 0],

        obstacle_trajectory[-1, 1],

        marker="x",

        s=100,

        label="Final Obstacle Position"

    )

    # Safety circle around final obstacle position

    safety_circle = plt.Circle(

        (

            obstacle_trajectory[-1, 0],

            obstacle_trajectory[-1, 1]

        ),

        obstacle.safe_distance,

        fill=False,

        linestyle="--",

        label="Safety Boundary"

    )

    plt.gca().add_patch(

        safety_circle

    )

    plt.xlabel(

        "X Position"

    )

    plt.ylabel(

        "Y Position"

    )

    plt.title(

        "Robot-Obstacle Relative Motion"

    )

    plt.axis("equal")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    save_figure(plt.gcf(), "robot_obstacle_trajectory.png")
    plt.show()

    # ============================================================
    # FINAL SUMMARY
    # ============================================================

    print()
    print("=" * 80)
    print("PHASE 6.1 EXPERIMENT COMPLETE")
    print("=" * 80)

    print()

    print(

        "Initial Minimum Singular Value:",

        minimum_singular_values[0]

    )

    print(

        "Final Minimum Singular Value:",

        minimum_singular_values[-1]

    )

    print()

    print(

        "Initial Adaptive Damping:",

        adaptive_damping_values[0]

    )

    print(

        "Final Adaptive Damping:",

        adaptive_damping_values[-1]

    )

    print()

    print(

        "Initial Obstacle Allocation:",

        obstacle_allocations[0]

    )

    print(

        "Final Obstacle Allocation:",

        obstacle_allocations[-1]

    )

    print()

    print(

        "Initial Surface Distance:",

        surface_distances[0]

    )

    print(

        "Final Surface Distance:",

        surface_distances[-1]

    )

    print()

    print(

        "Initial Combined Obstacle Risk:",

        combined_obstacle_risks[0]

    )

    print(

        "Final Combined Obstacle Risk:",

        combined_obstacle_risks[-1]

    )

    print()

    print("=" * 80)


if __name__ == "__main__":

    main()