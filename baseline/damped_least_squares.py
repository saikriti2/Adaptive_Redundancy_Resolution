"""
Damped Least Squares Inverse Kinematics

This is our baseline algorithm.

The standard equation is:

    q_dot =
        J^T
        (J J^T + lambda^2 I)^-1
        x_dot

The damping parameter prevents instability
near singular configurations.
"""

import numpy as np

from robot.jacobian import Jacobian


class DampedLeastSquares:

    def __init__(self, damping=0.08):

        self.damping = damping

        self.jacobian_solver = Jacobian()

    def compute_joint_velocity(
        self,
        joint_angles,
        desired_velocity
    ):
        """
        Compute joint velocity using DLS.
        """

        J = self.jacobian_solver.compute(
            joint_angles
        )

        n_joints = J.shape[1]

        identity = np.eye(n_joints)

        lambda_squared = self.damping ** 2

        # Damped pseudoinverse:
        #
        # J# =
        #
        # (J^T J + lambda^2 I)^-1 J^T

        J_dls = np.linalg.inv(
            J.T @ J
            + lambda_squared * identity
        ) @ J.T

        joint_velocity = J_dls @ desired_velocity

        return joint_velocity

    def compute_joint_velocity_svd(
        self,
        joint_angles,
        desired_velocity
    ):
        """
        Numerically stable SVD version.

        This implementation is useful when
        the matrix becomes badly conditioned.
        """

        J = self.jacobian_solver.compute(
            joint_angles
        )

        U, S, Vt = np.linalg.svd(J)

        damping = self.damping

        S_damped = np.zeros_like(S)

        for i, sigma in enumerate(S):

            S_damped[i] = (
                sigma
                /
                (sigma ** 2 + damping ** 2)
            )

        J_dls = (
            Vt.T[:, :len(S)]
            @ np.diag(S_damped)
            @ U.T
        )

        joint_velocity = J_dls @ desired_velocity

        return joint_velocity