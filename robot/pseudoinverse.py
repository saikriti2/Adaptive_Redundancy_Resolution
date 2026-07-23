"""
Adaptive Weighted Pseudoinverse

The pseudoinverse is computed using SVD
with a state-dependent damping factor.
"""

import numpy as np


class AdaptivePseudoinverse:

    def __init__(

        self,

        base_damping=0.02,

        maximum_damping=0.5,

        singularity_threshold=0.35

    ):

        self.base_damping = (
            base_damping
        )

        self.maximum_damping = (
            maximum_damping
        )

        self.singularity_threshold = (
            singularity_threshold
        )

    def compute_damping(
        self,
        minimum_singular_value
    ):
        """
        Adaptive damping.

        Far from singularity:

            damping ≈ base_damping

        Near singularity:

            damping increases smoothly
        """

        sigma = max(
            minimum_singular_value,
            1e-8
        )

        threshold = (
            self.singularity_threshold
        )

        if sigma >= threshold:

            return self.base_damping

        singularity_severity = (

            threshold - sigma
        ) / threshold

        damping = (

            self.base_damping

            +

            (

                self.maximum_damping
                -
                self.base_damping

            )

            *

            singularity_severity ** 2
        )

        return float(
            np.clip(
                damping,
                self.base_damping,
                self.maximum_damping
            )
        )

    def compute(
        self,
        J,
        minimum_singular_value
    ):
        """
        Compute adaptive damped pseudoinverse
        using SVD.
        """

        U, S, Vt = np.linalg.svd(
            J,
            full_matrices=True
        )

        damping = self.compute_damping(

            minimum_singular_value
        )

        # Damped singular-value inverse

        S_inverse = np.zeros_like(
            S
        )

        for i, sigma in enumerate(S):

            S_inverse[i] = (

                sigma
                /
                (
                    sigma ** 2
                    +
                    damping ** 2
                )
            )

        J_pseudoinverse = (

            Vt.T[:, :len(S)]

            @

            np.diag(
                S_inverse
            )

            @

            U.T
        )

        return (

            J_pseudoinverse,

            damping
        )