"""
Manipulability Analysis

Uses Singular Value Decomposition:

    J = U Sigma V^T

The singular values represent the ability of
the robot to produce motion in different directions.
"""

import numpy as np

from robot.jacobian import Jacobian


class ManipulabilityAnalyzer:

    def __init__(self):

        self.jacobian_solver = Jacobian()

    def singular_values(self, joint_angles):

        J = self.jacobian_solver.compute(joint_angles)

        singular_values = np.linalg.svd(
            J,
            compute_uv=False
        )

        return singular_values

    def yoshikawa_index(self, joint_angles):
        """
        Yoshikawa manipulability measure.

        For:

            J = U Sigma V^T

        manipulability is:

            w = product(sigma_i)

        For our 2D task:

            w = sigma_1 * sigma_2
        """

        singular_values = self.singular_values(joint_angles)

        manipulability = np.prod(singular_values)

        return float(manipulability)

    def minimum_singular_value(self, joint_angles):
        """
        Smallest singular value.

        A value close to zero indicates
        a near-singular configuration.
        """

        singular_values = self.singular_values(joint_angles)

        return float(np.min(singular_values))

    def condition_number(self, joint_angles):

        singular_values = self.singular_values(joint_angles)

        largest = np.max(singular_values)

        smallest = np.min(singular_values)

        if smallest < 1e-8:

            return np.inf

        return float(largest / smallest)

    def manipulability_ellipsoid(self, joint_angles):

        J = self.jacobian_solver.compute(joint_angles)

        U, S, Vt = np.linalg.svd(J)

        return U, S