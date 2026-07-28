"""
PHASE 6.3

Multi-Obstacle Dynamic Avoidance Experiment

Purpose:
    Validate CRB-NSR adaptive control against multiple moving obstacles.

Scenario:
    - Robot moves toward a desired task direction.
    - Multiple obstacles move dynamically.
    - Each obstacle computes:
        1. Distance risk
        2. Closing velocity risk
        3. Predicted collision risk
        4. Time-to-collision risk
    - The controller combines all obstacle risks.
    - Risk allocation is recorded over time.
    - Robot trajectory and obstacle trajectories are visualized.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulation.robot_model import Robot
from simulation.obstacle import MovingObstacle
from simulation.obstacle_manager import MultiObstacleManager


def save_figure(fig, filename):
    output_dir = Path(__file__).resolve().parent / "outputs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / filename
    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Saved figure: {output_path}")


def main():

    # ============================================================
    # INITIALIZATION
    # ============================================================

    robot = Robot()

    initial_robot_position = np.array(
        robot.get_end_effector(),
        dtype=float
    )

    print()
    print("=" * 90)
    print("PHASE 6.3 - MULTI-OBSTACLE DYNAMIC AVOIDANCE")
    print("=" * 90)
    print()

    print(
        "Initial Robot Position:",
        initial_robot_position
    )

    # ============================================================
    # CREATE MULTIPLE MOVING OBSTACLES
    # ============================================================

    obstacle_1 = MovingObstacle(
        position=initial_robot_position + np.array(
            [0.65, 0.00]
        ),

        velocity=np.array(
            [-0.05, 0.00]
        ),

        radius=0.12,

        safe_distance=0.45,

        prediction_horizon=2.0
    )

    obstacle_2 = MovingObstacle(
        position=initial_robot_position + np.array(
            [0.25, 0.45]
        ),

        velocity=np.array(
            [-0.015, -0.025]
        ),

        radius=0.10,

        safe_distance=0.40,

        prediction_horizon=2.0
    )

    obstacle_3 = MovingObstacle(
        position=initial_robot_position + np.array(
            [0.15, -0.45]
        ),

        velocity=np.array(
            [-0.01, 0.025]
        ),

        radius=0.10,

        safe_distance=0.40,

        prediction_horizon=2.0
    )

    obstacles = [

        obstacle_1,

        obstacle_2,

        obstacle_3

    ]

    # CONTRIBUTION 4 (Scalable Multi-Obstacle Framework):
    # instead of hand-rolling argmax selection inline in this script,
    # hand the obstacle list to the reusable MultiObstacleManager. It
    # updates every obstacle and always returns whichever ONE is most
    # critical right now -- the CRB-NSR controller below never needs
    # to know how many obstacles actually exist in the scene.
    obstacle_manager = MultiObstacleManager(obstacles)

    print()

    for index, obstacle in enumerate(
        obstacles,
        start=1
    ):

        print(
            f"Obstacle {index} Initial Position:",
            obstacle.position
        )

        print(
            f"Obstacle {index} Velocity:",
            obstacle.velocity
        )

    # ============================================================
    # HISTORY STORAGE
    # ============================================================

    robot_history = []

    obstacle_histories = [

        []

        for _ in obstacles

    ]

    time_history = []

    total_risk_history = []

    obstacle_risk_history = [

        []

        for _ in obstacles

    ]

    singularity_allocation_history = []

    joint_limit_allocation_history = []

    obstacle_allocation_history = []

    minimum_singular_value_history = []

    damping_history = []

    # ============================================================
    # SIMULATION PARAMETERS
    # ============================================================

    total_steps = 120

    dt = 0.05

    # ============================================================
    # SIMULATION LOOP
    # ============================================================

    for step in range(

        total_steps

    ):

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
        # RECORD CURRENT STATE
        # --------------------------------------------------------

        robot_history.append(

            current_robot_position.copy()

        )

        time_history.append(

            step * dt

        )

        for index, obstacle in enumerate(

            obstacles

        ):

            obstacle_histories[index].append(

                obstacle.position.copy()

            )

        # --------------------------------------------------------
        # COMPUTE RISK FOR EVERY OBSTACLE AND SELECT THE CRITICAL ONE
        # (Contribution 4: MultiObstacleManager)
        # --------------------------------------------------------

        critical_obstacle, critical_index, critical_risk = (

            obstacle_manager.get_critical_obstacle(

                current_robot_position,

                robot_velocity

            )

        )

        individual_risks = obstacle_manager.last_individual_risks

        for index, risk in enumerate(individual_risks):

            obstacle_risk_history[index].append(

                risk["combined"]

            )

        # --------------------------------------------------------
        # COMBINE MULTIPLE OBSTACLE RISKS
        # (worst-case risk across the whole scene, for logging)
        # --------------------------------------------------------

        combined_obstacle_risk = max(

            risk["combined"]

            for risk in individual_risks

        )

        total_risk_history.append(

            combined_obstacle_risk

        )

        # --------------------------------------------------------
        # DESIRED TASK MOTION
        # --------------------------------------------------------

        desired_velocity = np.array(

            [

                0.0,

                0.01

            ]

        )

        # --------------------------------------------------------
        # CRB-NSR ADAPTIVE CONTROLLER
        # (only the single most critical obstacle is passed in --
        # the controller itself is unchanged, per Contribution 4)
        # --------------------------------------------------------

        joint_velocity = robot.compute_adaptive_joint_velocity(

            desired_velocity,

            critical_obstacle,

            dt=dt

        )

        # --------------------------------------------------------
        # UPDATE ROBOT
        # --------------------------------------------------------

        robot.update(

            joint_velocity,

            dt=dt

        )

        # --------------------------------------------------------
        # UPDATE ALL OBSTACLES
        # --------------------------------------------------------

        for obstacle in obstacles:

            obstacle.update(

                dt=dt

            )

        # --------------------------------------------------------
        # RECORD ADAPTIVE ALLOCATION
        # --------------------------------------------------------

        if hasattr(

            robot,

            "last_risk_weights"

        ):

            weights = robot.last_risk_weights

            singularity_allocation_history.append(

                weights.get(

                    "singularity",

                    0.0

                )

            )

            joint_limit_allocation_history.append(

                weights.get(

                    "joint_limit",

                    0.0

                )

            )

            obstacle_allocation_history.append(

                weights.get(

                    "obstacle",

                    0.0

                )

            )

        else:

            singularity_allocation_history.append(

                0.0

            )

            joint_limit_allocation_history.append(

                0.0

            )

            obstacle_allocation_history.append(

                0.0

            )

        # --------------------------------------------------------
        # RECORD SINGULARITY AND DAMPING
        # --------------------------------------------------------

        if hasattr(

            robot,

            "get_minimum_singular_value"

        ):

            minimum_singular_value_history.append(

                robot.get_minimum_singular_value()

            )

        else:

            minimum_singular_value_history.append(

                0.0

            )

        if hasattr(

            robot,

            "last_damping"

        ):

            damping_history.append(

                robot.last_damping

            )

        else:

            damping_history.append(

                0.0

            )

        # --------------------------------------------------------
        # TERMINAL OUTPUT
        # --------------------------------------------------------

        if (

            step % 10 == 0

            or

            step == total_steps - 1

        ):

            print()

            print(

                "-" * 90

            )

            print(

                "Step:",

                step + 1

            )

            print()

            print(

                "Robot Position:",

                current_robot_position

            )

            print()

            for index, risk in enumerate(

                individual_risks,

                start=1

            ):

                print(

                    f"Obstacle {index} Risk:",

                    risk["combined"]

                )

            print()

            print(

                "Maximum Combined Obstacle Risk:",

                combined_obstacle_risk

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

    # ============================================================
    # CONVERT HISTORY TO NUMPY ARRAYS
    # ============================================================

    robot_history = np.array(

        robot_history

    )

    obstacle_histories = [

        np.array(

            history

        )

        for history in obstacle_histories

    ]

    time_history = np.array(

        time_history

    )

    total_risk_history = np.array(

        total_risk_history

    )

    singularity_allocation_history = np.array(

        singularity_allocation_history

    )

    joint_limit_allocation_history = np.array(

        joint_limit_allocation_history

    )

    obstacle_allocation_history = np.array(

        obstacle_allocation_history

    )

    minimum_singular_value_history = np.array(

        minimum_singular_value_history

    )

    damping_history = np.array(

        damping_history

    )

    # ============================================================
    # FIGURE 1
    # ROBOT AND MULTIPLE OBSTACLE TRAJECTORIES
    # ============================================================

    plt.figure(

        figsize=(

            12,

            8

        )

    )

    plt.plot(

        robot_history[:, 0],

        robot_history[:, 1],

        linewidth=2,

        label="Robot Trajectory"

    )

    for index, history in enumerate(

        obstacle_histories,

        start=1

    ):

        plt.plot(

            history[:, 0],

            history[:, 1],

            linewidth=2,

            label=f"Obstacle {index} Trajectory"

        )

        plt.scatter(

            history[0, 0],

            history[0, 1],

            s=100,

            label=f"Obstacle {index} Initial"

        )

        plt.scatter(

            history[-1, 0],

            history[-1, 1],

            s=100,

            marker="x",

            label=f"Obstacle {index} Final"

        )

    plt.scatter(

        robot_history[0, 0],

        robot_history[0, 1],

        s=120,

        label="Initial Robot Position"

    )

    plt.scatter(

        robot_history[-1, 0],

        robot_history[-1, 1],

        s=120,

        marker="x",

        label="Final Robot Position"

    )

    plt.title(

        "Multi-Obstacle Robot Avoidance Trajectories"

    )

    plt.xlabel(

        "X Position"

    )

    plt.ylabel(

        "Y Position"

    )

    plt.grid(

        True

    )

    plt.legend()

    plt.axis(

        "equal"

    )

    plt.tight_layout()

    save_figure(plt.gcf(), "phase_6_3_robot_trajectories.png")

    # ============================================================
    # FIGURE 2
    # INDIVIDUAL OBSTACLE RISKS
    # ============================================================

    plt.figure(

        figsize=(

            12,

            7

        )

    )

    for index, risk_history in enumerate(

        obstacle_risk_history,

        start=1

    ):

        plt.plot(

            time_history,

            risk_history,

            linewidth=2,

            label=f"Obstacle {index} Risk"

        )

    plt.plot(

        time_history,

        total_risk_history,

        linewidth=3,

        linestyle="--",

        label="Maximum Combined Risk"

    )

    plt.title(

        "Multi-Obstacle Risk Evolution"

    )

    plt.xlabel(

        "Simulation Time"

    )

    plt.ylabel(

        "Risk"

    )

    plt.grid(

        True

    )

    plt.legend()

    plt.tight_layout()

    save_figure(plt.gcf(), "phase_6_3_obstacle_risks.png")

    # ============================================================
    # FIGURE 3
    # ADAPTIVE RISK ALLOCATION
    # ============================================================

    plt.figure(

        figsize=(

            12,

            7

        )

    )

    plt.plot(

        time_history,

        singularity_allocation_history,

        linewidth=2,

        label="Singularity Allocation"

    )

    plt.plot(

        time_history,

        joint_limit_allocation_history,

        linewidth=2,

        label="Joint-Limit Allocation"

    )

    plt.plot(

        time_history,

        obstacle_allocation_history,

        linewidth=2,

        label="Obstacle Allocation"

    )

    plt.title(

        "Adaptive Risk Allocation Under Multiple Obstacles"

    )

    plt.xlabel(

        "Simulation Time"

    )

    plt.ylabel(

        "Risk Allocation"

    )

    plt.grid(

        True

    )

    plt.legend()

    plt.tight_layout()

    save_figure(plt.gcf(), "phase_6_3_risk_allocation.png")

    # ============================================================
    # FIGURE 4
    # SINGULARITY AND ADAPTIVE DAMPING
    # ============================================================

    figure, axis_1 = plt.subplots(

        figsize=(

            12,

            7

        )

    )

    axis_1.plot(

        time_history,

        minimum_singular_value_history,

        linewidth=2,

        label="Minimum Singular Value"

    )

    axis_1.set_xlabel(

        "Simulation Time"

    )

    axis_1.set_ylabel(

        "Minimum Singular Value"

    )

    axis_1.grid(

        True

    )

    axis_2 = axis_1.twinx()

    axis_2.plot(

        time_history,

        damping_history,

        linewidth=2,

        label="Adaptive Damping"

    )

    axis_2.set_ylabel(

        "Adaptive Damping"

    )

    plt.title(

        "Singularity Condition and Adaptive Damping"

    )

    figure.tight_layout()

    save_figure(figure, "phase_6_3_singularity_and_damping.png")

    # ============================================================
    # FINAL SUMMARY
    # ============================================================

    print()

    print("=" * 90)

    print(

        "PHASE 6.3 COMPLETE"

    )

    print("=" * 90)

    print()

    print(

        "Total Simulation Steps:",

        total_steps

    )

    print()

    print(

        "Final Robot Position:",

        robot_history[-1]

    )

    print()

    print(

        "Final Maximum Obstacle Risk:",

        total_risk_history[-1]

    )

    print()

    print(

        "Minimum Singular Value Observed:",

        np.min(

            minimum_singular_value_history

        )

    )

    print()

    print(

        "Maximum Adaptive Damping:",

        np.max(

            damping_history

        )

    )

    print()

    print(

        "Minimum Robot-Obstacle Distance Analysis Complete"

    )

    print()

    plt.show()


if __name__ == "__main__":

    main()