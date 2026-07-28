"""
Gradient-Based Redundancy Objectives

CRB-NSR Objective Functions:

1. Manipulability improvement
2. Joint-limit avoidance
3. Obstacle avoidance
"""

import numpy as np


class ObjectiveGradients:

    def __init__(

        self,

        joint_min,

        joint_max,

        manipulability_analyzer,

        forward_kinematics=None

    ):

        self.joint_min = np.array(

            joint_min,

            dtype=float

        )

        self.joint_max = np.array(

            joint_max,

            dtype=float

        )

        self.manipulability_analyzer = (

            manipulability_analyzer

        )

        self.forward_kinematics = (

            forward_kinematics

        )

    # =========================================================
    # NUMERICAL GRADIENT
    # =========================================================

    def numerical_gradient(

        self,

        function,

        q,

        epsilon=1e-5

    ):

        q = np.array(

            q,

            dtype=float

        )

        gradient = np.zeros_like(

            q

        )

        for i in range(

            len(q)

        ):

            q_plus = q.copy()

            q_minus = q.copy()

            q_plus[i] += epsilon

            q_minus[i] -= epsilon

            f_plus = function(

                q_plus

            )

            f_minus = function(

                q_minus

            )

            gradient[i] = (

                f_plus

                -

                f_minus

            ) / (

                2.0

                *

                epsilon

            )

        return gradient

    # =========================================================
    # MANIPULABILITY GRADIENT
    # =========================================================

    def manipulability_gradient(

        self,

        q

    ):

        def objective(

            configuration

        ):

            sigma_min = (

                self.manipulability_analyzer

                .minimum_singular_value(

                    configuration

                )

            )

            return sigma_min

        return self.numerical_gradient(

            objective,

            q

        )

    # =========================================================
    # JOINT CENTERING GRADIENT
    # =========================================================

    def joint_centering_gradient(

        self,

        q

    ):

        q = np.array(

            q,

            dtype=float

        )

        midpoint = (

            self.joint_min

            +

            self.joint_max

        ) / 2.0

        half_range = (

            self.joint_max

            -

            self.joint_min

        ) / 2.0

        normalized_position = (

            q

            -

            midpoint

        ) / half_range

        gradient = (

            -normalized_position

        )

        return gradient

    # =========================================================
    # JOINT LIMIT BARRIER GRADIENT
    # =========================================================

    def joint_limit_gradient(

        self,

        q,

        epsilon=1e-3

    ):

        q = np.array(

            q,

            dtype=float

        )

        lower_distance = (

            q

            -

            self.joint_min

            +

            epsilon

        )

        upper_distance = (

            self.joint_max

            -

            q

            +

            epsilon

        )

        gradient = (

            2.0

            /

            lower_distance ** 3

            -

            2.0

            /

            upper_distance ** 3

        )

        return -gradient

    # =========================================================
    # OBSTACLE COST
    # =========================================================

    def obstacle_cost(

        self,

        q,

        obstacle,

        robot_velocity=None

    ):

        """
        Obstacle cost based on the closest robot link to the obstacle.

        We evaluate every joint position, so the entire arm is
        considered, not only the end effector.

        CONTRIBUTION 5 (Risk Trend-Aware Budget Allocation) extension:
        if `robot_velocity` is supplied and the obstacle exposes a
        `predicted_closest_distance(...)` method (MovingObstacle
        does), this cost also reacts to how close the arm is
        PREDICTED to come to the obstacle in the near future -- not
        only how close it is right now. The cost barrier activates
        on whichever is more urgent: the current distance, or the
        predicted future distance. This is what lets the earlier
        risk-weight anticipation in RiskBudgetAllocator actually
        change the arm's motion, instead of only changing a weight
        that multiplies a still-zero gradient.

        If `robot_velocity` is None, this behaves exactly like the
        original, purely reactive obstacle cost (fully backward
        compatible).
        """

        if self.forward_kinematics is None:

            return 0.0

        positions = (

            self.forward_kinematics.compute(

                q

            )

        )

        obstacle_position = (

            obstacle.position

        )

        minimum_distance = np.inf

        for position in positions:

            position = np.array(

                position

            )

            distance = np.linalg.norm(

                position

                -

                obstacle_position

            )

            minimum_distance = min(

                minimum_distance,

                distance

            )

        effective_distance = (

            minimum_distance

            -

            obstacle.radius

        )

        safe_distance = (

            obstacle.safe_distance

        )

        # ---------------------------------------------------------
        # ANTICIPATORY (PREDICTED) DISTANCE
        # ---------------------------------------------------------
        # Approximate every arm link as moving with the end-effector's
        # current Cartesian velocity (a reasonable engineering
        # approximation -- the end-effector is normally the fastest
        # and most exposed point of the arm) and ask the obstacle
        # how close it predicts we will get if nothing changes.

        effective_distance_for_cost = effective_distance

        if (

            robot_velocity is not None

            and

            hasattr(obstacle, "predicted_closest_distance")

        ):

            end_effector_position = np.array(

                positions[-1]

            )

            predicted_distance = (

                obstacle.predicted_closest_distance(

                    end_effector_position,

                    robot_velocity

                )

            )

            predicted_effective_distance = (

                predicted_distance

                -

                obstacle.radius

            )

            # React to whichever is more urgent: what's true NOW,
            # or what's coming SOON.
            effective_distance_for_cost = min(

                effective_distance,

                predicted_effective_distance

            )

        if effective_distance_for_cost >= safe_distance:

            return 0.0

        distance = max(

            effective_distance_for_cost,

            1e-3

        )

        cost = (

            0.5

            *

            (

                1.0 / distance

                -

                1.0 / safe_distance

            )

            ** 2

        )

        return float(

            cost

        )

    # =========================================================
    # OBSTACLE AVOIDANCE GRADIENT
    # =========================================================

    def obstacle_gradient(

        self,

        q,

        obstacle,

        robot_velocity=None

    ):

        """
        Numerically computes the gradient
        of the obstacle cost.

        The gradient points in the direction
        that reduces obstacle cost.
        """

        def objective(

            configuration

        ):

            return self.obstacle_cost(

                configuration,

                obstacle,

                robot_velocity

            )

        gradient = self.numerical_gradient(

            objective,

            q,

            epsilon=1e-5

        )

        # We minimize the cost.

        return -gradient

    # =========================================================
    # FINAL BLENDED GRADIENT
    # =========================================================

    def blended_gradient(

        self,

        q,

        weights,

        obstacle=None,

        robot_velocity=None

    ):

        manipulability_gradient = (

            self.manipulability_gradient(

                q

            )

        )

        joint_limit_gradient = (

            self.joint_limit_gradient(

                q

            )

        )

        joint_centering_gradient = (

            self.joint_centering_gradient(

                q

            )

        )

        joint_gradient = (

            0.7

            *

            joint_limit_gradient

            +

            0.3

            *

            joint_centering_gradient

        )

        final_gradient = (

            weights["singularity"]

            *

            manipulability_gradient

            +

            weights["joint_limits"]

            *

            joint_gradient

        )

        # -----------------------------------------
        # Obstacle Contribution
        # -----------------------------------------

        if (

            obstacle is not None

            and

            weights["obstacles"] > 0.0

        ):

            obstacle_gradient = (

                self.obstacle_gradient(

                    q,

                    obstacle,

                    robot_velocity

                )

            )

            final_gradient += (

                weights["obstacles"]

                *

                obstacle_gradient

            )

        return final_gradient