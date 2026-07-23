"""
Jacobian Computation for a Planar N-DOF Robot
"""

import numpy as np

from robot.kinematics import ForwardKinematics


class Jacobian:

    def __init__(self):

        self.fk = ForwardKinematics()

    def compute(self, joint_angles):
        """
        Compute the planar position Jacobian.

        For a planar manipulator:

            x_dot = J * q_dot

        J has shape:

            2 x N

        where:

            Row 0 -> x velocity
            Row 1 -> y velocity
        """

        positions = self.fk.compute(joint_angles)

        end_effector = np.array(positions[-1])

        n_joints = len(joint_angles)

        J = np.zeros((2, n_joints))

        for i in range(n_joints):

            joint_position = np.array(positions[i])

            # Vector from joint i to end effector
            r = end_effector - joint_position

            # For a revolute planar joint:
            #
            # dx/dtheta = -dy
            # dy/dtheta =  dx

            J[0, i] = -r[1]
            J[1, i] = r[0]

        return J

    def verify_numerically(self, joint_angles, joint_velocity, epsilon=1e-6):
        """
        Numerical verification of the analytical Jacobian.

        This compares:

            J * q_dot

        against finite differences.
        """

        q = np.array(joint_angles, dtype=float)

        q_dot = np.array(joint_velocity, dtype=float)

        J = self.compute(q)

        analytical_velocity = J @ q_dot

        q_perturbed = q + epsilon * q_dot

        x_original = np.array(
            self.fk.end_effector(q)
        )

        x_perturbed = np.array(
            self.fk.end_effector(q_perturbed)
        )

        numerical_velocity = (
            x_perturbed - x_original
        ) / epsilon

        return analytical_velocity, numerical_velocity