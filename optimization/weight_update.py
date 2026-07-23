"""
CRB-NSR Risk Budget Allocation

Phase 6.2

Nonlinear Risk-Triggered Allocation

The allocator converts the current environmental
and robot-state risks into adaptive null-space
priority weights.

The main novelty is nonlinear risk amplification:

    A(R) = R + alpha * R^2 + beta * R^3

This creates a smooth low-risk response while
strongly amplifying high-risk situations.
"""

import numpy as np


class RiskBudgetAllocator:

    def __init__(

        self,

        alpha=1.5,

        beta=2.0,

        risk_floor=0.02,

        temperature=0.25

    ):

        # =====================================================
        # NONLINEAR AMPLIFICATION PARAMETERS
        # =====================================================

        self.alpha = float(

            alpha

        )

        self.beta = float(

            beta

        )

        # =====================================================
        # SMALL RISK FLOOR
        # =====================================================

        self.risk_floor = float(

            risk_floor

        )

        # =====================================================
        # NORMALIZATION TEMPERATURE
        # =====================================================

        self.temperature = float(

            temperature

        )

        # =====================================================
        # DIAGNOSTICS
        # =====================================================

        self.last_raw_risks = {

            "singularity": 0.0,

            "joint_limits": 0.0,

            "obstacles": 0.0

        }

        self.last_amplified_risks = {

            "singularity": 0.0,

            "joint_limits": 0.0,

            "obstacles": 0.0

        }

        self.last_weights = {

            "singularity": 1.0 / 3.0,

            "joint_limits": 1.0 / 3.0,

            "obstacles": 1.0 / 3.0

        }

    # =========================================================
    # NONLINEAR RISK AMPLIFICATION
    # =========================================================

    def amplify_risk(

        self,

        risk

    ):

        risk = float(

            np.clip(

                risk,

                0.0,

                1.0

            )

        )

        # -----------------------------------------------------
        # NONLINEAR AMPLIFICATION
        # -----------------------------------------------------

        amplified_risk = (

            risk

            +

            self.alpha

            *

            risk

            **

            2

            +

            self.beta

            *

            risk

            **

            3

        )

        return float(

            max(

                amplified_risk,

                0.0

            )

        )

    # =========================================================
    # COMPUTE RISK WEIGHTS
    # =========================================================

    def compute_weights(

        self,

        singularity_risk,

        joint_limit_risk,

        obstacle_risk

    ):

        # =====================================================
        # CLIP INPUT RISKS
        # =====================================================

        singularity_risk = float(

            np.clip(

                singularity_risk,

                0.0,

                1.0

            )

        )

        joint_limit_risk = float(

            np.clip(

                joint_limit_risk,

                0.0,

                1.0

            )

        )

        obstacle_risk = float(

            np.clip(

                obstacle_risk,

                0.0,

                1.0

            )

        )

        # =====================================================
        # STORE RAW RISKS
        # =====================================================

        self.last_raw_risks = {

            "singularity": singularity_risk,

            "joint_limits": joint_limit_risk,

            "obstacles": obstacle_risk

        }

        # =====================================================
        # NONLINEAR AMPLIFICATION
        # =====================================================

        amplified_singularity = (

            self.amplify_risk(

                singularity_risk

            )

        )

        amplified_joint_limits = (

            self.amplify_risk(

                joint_limit_risk

            )

        )

        amplified_obstacles = (

            self.amplify_risk(

                obstacle_risk

            )

        )

        # =====================================================
        # STORE AMPLIFIED VALUES
        # =====================================================

        self.last_amplified_risks = {

            "singularity": amplified_singularity,

            "joint_limits": amplified_joint_limits,

            "obstacles": amplified_obstacles

        }

        # =====================================================
        # RISK VECTOR
        # =====================================================

        amplified_vector = np.array(

            [

                amplified_singularity,

                amplified_joint_limits,

                amplified_obstacles

            ],

            dtype=float

        )

        # =====================================================
        # ADD SMALL NUMERICAL FLOOR
        # =====================================================

        amplified_vector += (

            self.risk_floor

        )

        # =====================================================
        # TEMPERATURE NORMALIZATION
        # =====================================================

        scaled_vector = (

            amplified_vector

            /

            max(

                self.temperature,

                1e-8

            )

        )

        # -----------------------------------------------------
        # NUMERICALLY STABLE SOFTMAX
        # -----------------------------------------------------

        scaled_vector -= np.max(

            scaled_vector

        )

        exponentials = np.exp(

            scaled_vector

        )

        denominator = np.sum(

            exponentials

        )

        if denominator < 1e-12:

            weights = np.ones(

                3

            )

            weights /= np.sum(

                weights

            )

        else:

            weights = (

                exponentials

                /

                denominator

            )

        # =====================================================
        # STORE WEIGHTS
        # =====================================================

        self.last_weights = {

            "singularity": float(

                weights[0]

            ),

            "joint_limits": float(

                weights[1]

            ),

            "obstacles": float(

                weights[2]

            )

        }

        return self.last_weights

    # =========================================================
    # GET LAST DIAGNOSTICS
    # =========================================================

    def get_diagnostics(

        self

    ):

        return {

            "raw_risks": self.last_raw_risks,

            "amplified_risks": self.last_amplified_risks,

            "weights": self.last_weights

        }