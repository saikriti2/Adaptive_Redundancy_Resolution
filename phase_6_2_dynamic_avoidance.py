"""
PHASE 6.2

Dynamic Obstacle Avoidance Validation

This experiment validates whether the CRB-NSR controller can:

1. Detect a moving obstacle
2. Predict future collision risk
3. Adapt risk allocation
4. Modify robot motion
5. Maintain safe separation
6. Avoid the moving obstacle dynamically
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

    # =====================================================
    # INITIALIZATION
    # =====================================================

    robot = Robot()

    initial_robot_position = np.array(
        robot.get_end_effector(),
        dtype=float
    )

    # =====================================================
    # OBSTACLE INITIALIZATION
    # =====================================================

    obstacle_start = (

        initial_robot_position

        +

        np.array([

            0.65,

            0.0

        ])

    )

    obstacle_velocity = np.array([

        -0.06,

        0.0

    ])

    obstacle = MovingObstacle(

        position=obstacle_start,

        velocity=obstacle_velocity,

        radius=0.12,

        safe_distance=0.45,

        prediction_horizon=2.0

    )

    # =====================================================
    # PRINT HEADER
    # =====================================================

    print()

    print("=" * 90)

    print(

        "PHASE 6.2 - DYNAMIC OBSTACLE AVOIDANCE VALIDATION"

    )

    print("=" * 90)

    print()

    print(

        "Initial Robot Position:",

        initial_robot_position

    )

    print()

    print(

        "Initial Obstacle Position:",

        obstacle.position

    )

    print()

    print(

        "Obstacle Velocity:",

        obstacle.velocity

    )

    # =====================================================
    # DATA STORAGE
    # =====================================================

    robot_positions = []

    obstacle_positions = []

    surface_distances = []

    predicted_distances = []

    combined_risks = []

    distance_risks = []

    closing_velocity_risks = []

    prediction_risks = []

    time_to_collision_risks = []

    singular_values = []

    damping_values = []

    singularity_allocations = []

    joint_limit_allocations = []

    obstacle_allocations = []

    time_to_collision_values = []

    # =====================================================
    # SIMULATION PARAMETERS
    # =====================================================

    steps = 100

    dt = 0.05

    # =====================================================
    # SIMULATION
    # =====================================================

    for step in range(steps):

        # -------------------------------------------------
        # CURRENT ROBOT POSITION
        # -------------------------------------------------

        current_robot_position = np.array(

            robot.get_end_effector(),

            dtype=float

        )

        # -------------------------------------------------
        # CURRENT ROBOT VELOCITY
        # -------------------------------------------------

        current_robot_velocity = np.array(

            robot.get_end_effector_velocity(),

            dtype=float

        )

        # -------------------------------------------------
        # COMPUTE RISK
        # -------------------------------------------------

        risk = obstacle.compute_risk(

            current_robot_position,

            current_robot_velocity

        )

        # -------------------------------------------------
        # DESIRED TASK MOTION
        # -------------------------------------------------

        desired_velocity = np.array([

            0.0,

            0.01

        ])

        # -------------------------------------------------
        # CRB-NSR CONTROLLER
        # -------------------------------------------------

        joint_velocity = (

            robot.compute_adaptive_joint_velocity(

                desired_velocity,

                obstacle

            )

        )

        # -------------------------------------------------
        # UPDATE ROBOT
        # -------------------------------------------------

        robot.update(

            joint_velocity,

            dt=dt

        )

        # -------------------------------------------------
        # UPDATE OBSTACLE
        # -------------------------------------------------

        obstacle.update(

            dt=dt

        )

        # -------------------------------------------------
        # NEW ROBOT POSITION
        # -------------------------------------------------

        new_robot_position = np.array(

            robot.get_end_effector(),

            dtype=float

        )

        # -------------------------------------------------
        # DISTANCE MEASUREMENTS
        # -------------------------------------------------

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

        predicted_closest_distance = (

            obstacle.predicted_closest_distance(

                new_robot_position,

                current_robot_velocity

            )

        )

        time_to_collision = (

            obstacle.time_of_closest_approach(

                new_robot_position,

                current_robot_velocity

            )

        )

        # =================================================
        # STORE DATA
        # =================================================

        robot_positions.append(

            new_robot_position.copy()

        )

        obstacle_positions.append(

            obstacle.position.copy()

        )

        surface_distances.append(

            surface_distance

        )

        predicted_distances.append(

            predicted_closest_distance

        )

        combined_risks.append(

            risk["combined"]

        )

        distance_risks.append(

            risk["distance"]

        )

        closing_velocity_risks.append(

            risk["closing_velocity"]

        )

        prediction_risks.append(

            risk["prediction"]

        )

        time_to_collision_risks.append(

            risk["time_to_collision"]

        )

        singular_values.append(

            robot.get_minimum_singular_value()

        )

        damping_values.append(

            robot.last_damping

        )

        time_to_collision_values.append(

            time_to_collision

        )

        # -------------------------------------------------
        # RISK ALLOCATION
        # -------------------------------------------------

        weights = robot.last_risk_weights

        singularity_allocations.append(

            weights.get(

                "singularity",

                0.0

            )

        )

        joint_limit_allocations.append(

            weights.get(

                "joint_limit",

                0.0

            )

        )

        obstacle_allocations.append(

            weights.get(

                "obstacle",

                0.0

            )

        )

        # =================================================
        # OUTPUT
        # =================================================

        print()

        print("-" * 90)

        print(

            "Step:",

            step + 1

        )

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

            "Predicted Closest Distance:",

            predicted_closest_distance

        )

        print(

            "Time of Closest Approach:",

            time_to_collision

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

            "Minimum Singular Value:",

            robot.get_minimum_singular_value()

        )

        print(

            "Adaptive Damping:",

            robot.last_damping

        )

    # =====================================================
    # CONVERT DATA TO NUMPY ARRAYS
    # =====================================================

    robot_positions = np.array(

        robot_positions,

        dtype=float

    )

    obstacle_positions = np.array(

        obstacle_positions,

        dtype=float

    )

    surface_distances = np.array(

        surface_distances,

        dtype=float

    )

    predicted_distances = np.array(

        predicted_distances,

        dtype=float

    )

    combined_risks = np.array(

        combined_risks,

        dtype=float

    )

    singular_values = np.array(

        singular_values,

        dtype=float

    )

    damping_values = np.array(

        damping_values,

        dtype=float

    )

    singularity_allocations = np.array(

        singularity_allocations,

        dtype=float

    )

    joint_limit_allocations = np.array(

        joint_limit_allocations,

        dtype=float

    )

    obstacle_allocations = np.array(

        obstacle_allocations,

        dtype=float

    )

    # =====================================================
    # FIGURE 1
    # ROBOT AND OBSTACLE TRAJECTORIES
    # =====================================================

    plt.figure(

        figsize=(12, 8)

    )

    plt.plot(

        robot_positions[:, 0],

        robot_positions[:, 1],

        label="Robot Trajectory",

        linewidth=2

    )

    plt.plot(

        obstacle_positions[:, 0],

        obstacle_positions[:, 1],

        label="Obstacle Trajectory",

        linewidth=2

    )

    plt.scatter(

        initial_robot_position[0],

        initial_robot_position[1],

        s=100,

        label="Initial Robot Position"

    )

    plt.scatter(

        robot_positions[-1, 0],

        robot_positions[-1, 1],

        s=100,

        marker="x",

        label="Final Robot Position"

    )

    plt.scatter(

        obstacle_start[0],

        obstacle_start[1],

        s=100,

        label="Initial Obstacle Position"

    )

    plt.scatter(

        obstacle_positions[-1, 0],

        obstacle_positions[-1, 1],

        s=100,

        marker="x",

        label="Final Obstacle Position"

    )

    safety_circle = plt.Circle(

        (

            initial_robot_position[0],

            initial_robot_position[1]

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

    plt.grid()

    plt.legend()

    plt.axis(

        "equal"

    )

    plt.tight_layout()

    save_figure(plt.gcf(), "phase_6_2_robot_obstacle_trajectory.png")
    plt.show()

    # =====================================================
    # FIGURE 2
    # CURRENT AND PREDICTED DISTANCE
    # =====================================================

    plt.figure(

        figsize=(12, 8)

    )

    steps_axis = np.arange(

        1,

        steps + 1

    )

    plt.plot(

        steps_axis,

        surface_distances,

        label="Current Surface Distance",

        linewidth=2

    )

    plt.plot(

        steps_axis,

        predicted_distances,

        label="Predicted Closest Distance",

        linewidth=2

    )

    plt.axhline(

        obstacle.safe_distance,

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

    plt.grid()

    plt.legend()

    plt.tight_layout()

    save_figure(plt.gcf(), "phase_6_2_distance_comparison.png")
    plt.show()

    # =====================================================
    # FIGURE 3
    # ADAPTIVE RISK ALLOCATION
    # =====================================================

    plt.figure(

        figsize=(12, 8)

    )

    plt.plot(

        steps_axis,

        singularity_allocations,

        label="Singularity Allocation",

        linewidth=2

    )

    plt.plot(

        steps_axis,

        joint_limit_allocations,

        label="Joint-Limit Allocation",

        linewidth=2

    )

    plt.plot(

        steps_axis,

        obstacle_allocations,

        label="Obstacle Allocation",

        linewidth=2

    )

    plt.xlabel(

        "Simulation Step"

    )

    plt.ylabel(

        "Risk Allocation"

    )

    plt.title(

        "Adaptive Risk Allocation Over Time"

    )

    plt.grid()

    plt.legend()

    plt.tight_layout()

    save_figure(plt.gcf(), "phase_6_2_risk_allocation.png")
    plt.show()

    # =====================================================
    # FIGURE 4
    # SINGULARITY AND ADAPTIVE DAMPING
    # =====================================================

    fig, ax1 = plt.subplots(

        figsize=(12, 8)

    )

    ax1.plot(

        steps_axis,

        singular_values,

        linewidth=2

    )

    ax1.set_xlabel(

        "Simulation Step"

    )

    ax1.set_ylabel(

        "Minimum Singular Value"

    )

    ax1.grid()

    ax2 = ax1.twinx()

    ax2.plot(

        steps_axis,

        damping_values,

        linewidth=2

    )

    ax2.set_ylabel(

        "Adaptive Damping"

    )

    plt.title(

        "Singularity Condition and Adaptive Damping"

    )

    plt.tight_layout()

    save_figure(fig, "phase_6_2_singularity_and_damping.png")
    plt.show()

    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    print()

    print("=" * 90)

    print(

        "PHASE 6.2 VALIDATION SUMMARY"

    )

    print("=" * 90)

    print()

    print(

        "Minimum Surface Distance:",

        np.min(surface_distances)

    )

    print()

    print(

        "Minimum Predicted Distance:",

        np.min(predicted_distances)

    )

    print()

    print(

        "Maximum Combined Risk:",

        np.max(combined_risks)

    )

    print()

    print(

        "Final Surface Distance:",

        surface_distances[-1]

    )

    print()

    print(

        "Final Predicted Distance:",

        predicted_distances[-1]

    )

    print()

    print(

        "Final Obstacle Risk Allocation:",

        obstacle_allocations[-1]

    )

    print()

    if np.min(surface_distances) >= 0.0:

        print(

            "RESULT: NO PHYSICAL COLLISION DETECTED"

        )

    else:

        print(

            "RESULT: COLLISION DETECTED"

        )

    print()

    if np.min(predicted_distances) >= 0.0:

        print(

            "RESULT: PREDICTED TRAJECTORY REMAINED SAFE"

        )

    else:

        print(

            "RESULT: PREDICTED COLLISION RISK DETECTED"

        )

    print()

    print("=" * 90)


if __name__ == "__main__":

    main()