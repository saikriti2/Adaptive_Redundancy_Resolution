"""
CRB-NSR Cost Functions

Context-Risk-Budgeted Null-Space Resolution

This file defines the safety objectives used by the
adaptive redundancy controller.
"""

import numpy as np


class CostFunctions:

    def __init__(
        self,
        joint_min,
        joint_max,
        safe_singular_value=0.35
    ):

        self.joint_min = np.array(
            joint_min,
            dtype=float
        )

        self.joint_max = np.array(
            joint_max,
            dtype=float
        )

        self.safe_singular_value = (
            safe_singular_value
        )

    # ==================================================
    # 1. MANIPULABILITY COST
    # ==================================================

    def manipulability_cost(
        self,
        minimum_singular_value
    ):
        """
        Calculates singularity risk.

        The cost remains low when the robot is
        comfortably away from singularity.

        As sigma_min approaches zero, the cost increases.
        """

        sigma = max(
            minimum_singular_value,
            1e-8
        )

        safe_sigma = (
            self.safe_singular_value
        )

        deficit = max(
            0.0,
            safe_sigma - sigma
        )

        normalized_deficit = (
            deficit / safe_sigma
        )

        cost = (
            normalized_deficit ** 2
        )

        return float(cost)

    # ==================================================
    # 2. JOINT LIMIT COST
    # ==================================================

    def joint_limit_cost(
        self,
        joint_angles
    ):
        """
        Barrier-based joint-limit cost.

        The cost rises sharply near either
        joint limit.
        """

        q = np.array(
            joint_angles,
            dtype=float
        )

        lower_distance = (
            q - self.joint_min
        )

        upper_distance = (
            self.joint_max - q
        )

        epsilon = 1e-3

        lower_barrier = (
            1.0 /
            (lower_distance + epsilon) ** 2
        )

        upper_barrier = (
            1.0 /
            (upper_distance + epsilon) ** 2
        )

        total_cost = (
            lower_barrier
            +
            upper_barrier
        )

        # Normalize to prevent the cost
        # from becoming excessively large.

        cost = np.mean(
            total_cost
        )

        return float(cost)

    # ==================================================
    # 3. NORMALIZED JOINT LIMIT RISK
    # ==================================================

    def joint_limit_risk(
        self,
        joint_angles
    ):
        """
        Returns a normalized risk between 0 and 1.

        0 -> safely inside joint range

        1 -> extremely close to a joint limit
        """

        q = np.array(
            joint_angles,
            dtype=float
        )

        ranges = (
            self.joint_max
            -
            self.joint_min
        )

        distance_from_lower = (
            q - self.joint_min
        ) / ranges

        distance_from_upper = (
            self.joint_max - q
        ) / ranges

        minimum_normalized_distance = np.minimum(
            distance_from_lower,
            distance_from_upper
        )

        closest_joint_distance = np.min(
            minimum_normalized_distance
        )

        risk = 1.0 - (
            closest_joint_distance * 2.0
        )

        risk = np.clip(
            risk,
            0.0,
            1.0
        )

        return float(risk)