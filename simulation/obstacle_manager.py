"""
simulation/obstacle_manager.py

CONTRIBUTION 4 (Scalable Multi-Obstacle Framework)

Phase 6.3 originally selected the single most dangerous obstacle using
inline argmax logic written directly inside the experiment script. That
works, but it isn't reusable: any new script that wants multi-obstacle
support would have to copy-paste that logic.

This module extracts that behaviour into a proper, reusable class,
`MultiObstacleManager`, that:

    1. Owns a list of `MovingObstacle` instances.
    2. Updates all of them every timestep.
    3. Computes EVERY obstacle's risk (Contribution 2's predictive,
       multi-component risk model) against the robot's current state.
    4. Selects the single most critical obstacle (highest combined risk)
       and hands ONLY that one to the existing CRB-NSR controller.

Because the controller (`Robot.compute_adaptive_joint_velocity`) still
only ever receives one `MovingObstacle` object, the core optimization
framework (risk allocation, null-space projection, adaptive damping)
does not need to know or care how many obstacles exist in the scene --
exactly the design goal stated in Contribution 4: "prioritizing the most
critical threat without changing the core optimization framework."

This also makes it trivial to later swap in a smarter selection
strategy (e.g. blending the top-2 most critical obstacles) without
touching the robot/optimization code at all.
"""

import numpy as np


class MultiObstacleManager:

    def __init__(self, obstacles=None):
        """
        obstacles : optional list of MovingObstacle instances to start
                    with. More can be added later via add_obstacle().
        """
        self.obstacles = list(obstacles) if obstacles is not None else []

        # Diagnostics from the most recent call to
        # get_critical_obstacle() / update_and_select().
        self.last_individual_risks = []
        self.last_critical_index = None
        self.last_scene_risk = 0.0

    # =========================================================
    # OBSTACLE REGISTRATION
    # =========================================================

    def add_obstacle(self, obstacle):
        self.obstacles.append(obstacle)

    def clear(self):
        self.obstacles = []

    def __len__(self):
        return len(self.obstacles)

    # =========================================================
    # UPDATE ALL OBSTACLES
    # =========================================================

    def update_all(self, dt):
        """Advance every managed obstacle's position by one timestep."""
        for obstacle in self.obstacles:
            obstacle.update(dt)

    # =========================================================
    # RISK EVALUATION
    # =========================================================

    def evaluate_all_risks(self, robot_position, robot_velocity):
        """
        Compute the predictive multi-component risk (Contribution 2)
        for every managed obstacle against the current robot state.

        Returns a list of risk dicts, in the same order as
        self.obstacles, each containing:
            distance, closing_velocity, prediction,
            time_to_collision, combined
        """
        risks = [
            obstacle.compute_risk(robot_position, robot_velocity)
            for obstacle in self.obstacles
        ]
        self.last_individual_risks = risks
        return risks

    def scene_risk(self, robot_position, robot_velocity):
        """
        A single aggregate risk value for the WHOLE scene: the maximum
        combined risk across all obstacles. Useful for logging / plots
        even when only the single most-critical obstacle is actually
        fed to the controller.
        """
        if not self.obstacles:
            self.last_scene_risk = 0.0
            return 0.0

        risks = self.evaluate_all_risks(robot_position, robot_velocity)
        self.last_scene_risk = max(risk["combined"] for risk in risks)
        return self.last_scene_risk

    # =========================================================
    # CRITICAL-OBSTACLE SELECTION  (Contribution 4's core idea)
    # =========================================================

    def get_critical_obstacle(self, robot_position, robot_velocity):
        """
        Evaluate every obstacle's risk and return the single MOST
        CRITICAL one (highest combined risk), along with its index and
        risk dict. Returns (None, None, None) if there are no obstacles.

        This is the function that lets an arbitrary number of moving
        obstacles be handled by a controller designed for exactly one:
        only the worst threat is ever passed downstream.
        """
        if not self.obstacles:
            self.last_individual_risks = []
            self.last_critical_index = None
            return None, None, None

        risks = self.evaluate_all_risks(robot_position, robot_velocity)

        critical_index = int(
            np.argmax([risk["combined"] for risk in risks])
        )

        self.last_critical_index = critical_index

        critical_obstacle = self.obstacles[critical_index]
        critical_risk = risks[critical_index]

        return critical_obstacle, critical_index, critical_risk

    # =========================================================
    # CONVENIENCE: UPDATE + SELECT IN ONE CALL
    # =========================================================

    def step(self, dt, robot_position, robot_velocity):
        """
        Advance all obstacles by dt, then return the currently most
        critical one. Typical per-timestep usage:

            obstacle, idx, risk = manager.step(dt, ee_pos, ee_vel)
            joint_velocity = robot.compute_adaptive_joint_velocity(
                desired_velocity, obstacle, dt=dt
            )
        """
        self.update_all(dt)
        return self.get_critical_obstacle(robot_position, robot_velocity)
