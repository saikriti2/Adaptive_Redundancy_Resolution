"""
Risk-Budgeted Null-Space Controller

This combines:

1. Task-space motion
2. Manipulability improvement
3. Joint-limit avoidance
4. Future obstacle avoidance

using adaptive risk weights.
"""

import numpy as np


class NullSpaceController:

    def __init__(

        self,

        nullspace_gain=1.0

    ):

        self.nullspace_gain = (
            nullspace_gain
        )

    def projection_matrix(

        self,

        J_pseudoinverse,

        J
    ):
        """
        Null-space projection:

            N = I - J#J
        """

        number_of_joints = (
            J.shape[1]
        )

        identity = np.eye(
            number_of_joints
        )

        N = (

            identity
            -
            J_pseudoinverse @ J
        )

        return N

    def compute(
        self,
        J,
        J_pseudoinverse,
        task_velocity,
        objective_gradient,
        gain=None
    ):
        """
        Compute final joint velocity.

        q_dot =

            J# x_dot

            +

            N * objective_gradient
        """

        if gain is None:

            gain = (
                self.nullspace_gain
            )

        task_motion = (

            J_pseudoinverse
            @
            task_velocity
        )

        N = self.projection_matrix(

            J_pseudoinverse,

            J
        )

        nullspace_motion = (

            N
            @
            objective_gradient
        )

        joint_velocity = (

            task_motion

            +

            gain
            *
            nullspace_motion
        )

        return joint_velocity